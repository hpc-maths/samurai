// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Characterization tests for the finite-volume operators of schemes/fv/.
//
// Before any refactoring of schemes/fv/ (Improvement guide 04), these tests
// freeze the current behaviour of the explicit operators on:
//   - a tiny uniform mesh   -> local exactness on polynomials (interior cells);
//   - a refined uniform mesh -> convergence order;
//   - a hand-built two-level mesh -> conservation and level-jump fluxes;
//   - (with PETSc) explicit application vs assembled matrix.
//
// The assertions target *interior* cells (far enough from the boundary that the
// stencil only reads real cells), so they do not depend on the boundary
// condition. A boundary condition is nonetheless attached to every field
// because the explicit application applies it while filling the ghosts.

#include <array>
#include <cmath>
#include <limits>
#include <type_traits>

#include <gtest/gtest.h>

#include <samurai/algorithm/update_ghost_mr.hpp>
#include <samurai/amr/mesh.hpp>
#include <samurai/bc.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#ifdef SAMURAI_WITH_PETSC
#include <samurai/petsc/utils.hpp>
#endif

#include "test_common.hpp"

namespace samurai
{
    namespace
    {
        // ---------------------------------------------------------------------
        // Helpers
        // ---------------------------------------------------------------------

        // Uniform mesh on the unit box [0,1]^dim with 2^level cells per direction.
        // `max_stencil_size` must be raised for wide schemes such as WENO5 (6).
        template <std::size_t dim>
        auto uniform_mesh(std::size_t level, std::size_t max_stencil_size = 2)
        {
            using Box     = samurai::Box<double, dim>;
            using point_t = typename Box::point_t;
            point_t corner1, corner2;
            corner1.fill(0.);
            corner2.fill(1.);
            Box box(corner1, corner2);
            auto cfg = samurai::mesh_config<dim>().min_level(level).max_level(level).max_stencil_size(static_cast<int>(max_stencil_size));
            return samurai::mra::make_mesh(box, cfg);
        }

        // A cell is "interior" for a stencil of half-width `half_width` when every
        // index stays at distance >= half_width from both domain borders. On such a
        // cell the operator stencil only reads real cells, so the result does not
        // depend on the boundary condition.
        template <class Cell>
        bool is_interior(const Cell& cell, std::size_t nb_cells_per_dir, std::size_t half_width)
        {
            const auto w  = static_cast<long long>(half_width);
            const auto nx = static_cast<long long>(nb_cells_per_dir);
            for (std::size_t d = 0; d < Cell::dim; ++d)
            {
                const auto i = static_cast<long long>(cell.indices[d]);
                if (i < w || i > nx - 1 - w)
                {
                    return false;
                }
            }
            return true;
        }

        constexpr double tol = 1e-11;
    }

    // =====================================================================
    //  Local exactness on a uniform mesh
    // =====================================================================

    // Diffusion discretizes -Laplacian (with a diagonal diffusion tensor K).
    // For u = sum_d ( K-independent quadratic ), -div(K grad u) is the constant
    //   -sum_d K_d * d^2u/dx_d^2.
    template <std::size_t dim>
    void check_diffusion_exact()
    {
        const std::size_t level = 3; // 8 cells per direction
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_scalar_field<double>("u", mesh);

        // u(x) = sum_d ( (d+1) x_d^2 + (d+2) x_d ) + 3
        auto exact = [](const auto& x)
        {
            double v = 3.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                v += static_cast<double>(d + 1) * x(d) * x(d) + static_cast<double>(d + 2) * x(d);
            }
            return v;
        };
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = exact(cell.center());
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        DiffCoeff<dim> K;
        for (std::size_t d = 0; d < dim; ++d)
        {
            K(d) = static_cast<double>(d + 1);
        }
        // -sum_d K_d * (2*(d+1))
        double expected = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            expected -= K(d) * 2. * static_cast<double>(d + 1);
        }

        auto diff   = make_diffusion_order2<decltype(u)>(K);
        auto result = diff(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              EXPECT_NEAR(result[cell], expected, tol) << "dim=" << dim;
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, diffusion_exact_1d)
    {
        check_diffusion_exact<1>();
    }

    TEST(fv_operators, diffusion_exact_2d)
    {
        check_diffusion_exact<2>();
    }

    TEST(fv_operators, diffusion_exact_3d)
    {
        check_diffusion_exact<3>();
    }

    // Linear (upwind) convection with constant velocity computes div(v u) = v.grad(u).
    // For a linear field u = sum_d b_d x_d, this is the constant sum_d v_d b_d,
    // reproduced exactly by upwind (backward/forward difference of a linear field).
    template <std::size_t dim>
    void check_convection_exact()
    {
        const std::size_t level = 3;
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_scalar_field<double>("u", mesh);

        std::array<double, dim> b;
        for (std::size_t d = 0; d < dim; ++d)
        {
            b[d] = static_cast<double>(d + 2);
        }
        auto exact = [&](const auto& x)
        {
            double v = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                v += b[d] * x(d);
            }
            return v;
        };
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = exact(cell.center());
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        VelocityVector<dim> velocity;
        double expected = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            velocity(d) = static_cast<double>(d + 1);
            expected += velocity(d) * b[d];
        }

        auto conv   = make_convection_upwind<decltype(u)>(velocity);
        auto result = conv(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              EXPECT_NEAR(result[cell], expected, tol) << "dim=" << dim;
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, convection_upwind_exact_1d)
    {
        check_convection_exact<1>();
    }

    TEST(fv_operators, convection_upwind_exact_2d)
    {
        check_convection_exact<2>();
    }

    TEST(fv_operators, convection_upwind_exact_3d)
    {
        check_convection_exact<3>();
    }

    // Gradient of a linear scalar field u = sum_d b_d x_d + c is the constant vector b.
    template <std::size_t dim>
    void check_gradient_exact()
    {
        const std::size_t level = 3;
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_scalar_field<double>("u", mesh);

        std::array<double, dim> b;
        for (std::size_t d = 0; d < dim; ++d)
        {
            b[d] = static_cast<double>(d + 1);
        }
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double v = 0.5;
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              v += b[d] * cell.center(d);
                          }
                          u[cell] = v;
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        auto grad   = make_gradient_order2<decltype(u)>();
        auto result = grad(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  EXPECT_NEAR(result[cell](d), b[d], tol) << "dim=" << dim << " d=" << d;
                              }
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, gradient_exact_1d)
    {
        check_gradient_exact<1>();
    }

    TEST(fv_operators, gradient_exact_2d)
    {
        check_gradient_exact<2>();
    }

    TEST(fv_operators, gradient_exact_3d)
    {
        check_gradient_exact<3>();
    }

    // Divergence of a linear vector field u_d = sum_j A_dj x_j + c_d is the
    // constant sum_d A_dd.
    template <std::size_t dim>
    void check_divergence_exact()
    {
        const std::size_t level = 3;
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_vector_field<double, dim>("u", mesh);

        // A_dj = (d+1) + j ; diagonal terms A_dd used for the expected divergence.
        auto A = [](std::size_t d, std::size_t j)
        {
            return static_cast<double>(d + 1 + j);
        };
        double expected = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            expected += A(d, d);
        }
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              double v = static_cast<double>(d);
                              for (std::size_t j = 0; j < dim; ++j)
                              {
                                  v += A(d, j) * cell.center(j);
                              }
                              u[cell](d) = v;
                          }
                      });
        // Homogeneous Dirichlet on every component (functional form works for any n_comp).
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> zero;
                                  zero.fill(0.);
                                  return zero;
                              });

        auto div    = make_divergence_order2<decltype(u)>();
        auto result = div(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              EXPECT_NEAR(result[cell], expected, tol) << "dim=" << dim;
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, divergence_exact_1d)
    {
        check_divergence_exact<1>();
    }

    TEST(fv_operators, divergence_exact_2d)
    {
        check_divergence_exact<2>();
    }

    TEST(fv_operators, divergence_exact_3d)
    {
        check_divergence_exact<3>();
    }

    // Same operators applied to a vector field (n_comp == dim), to cover the
    // vector code path of the schemes (n_comp x n_comp coefficient matrices).
    // Each component is an independent polynomial, so the operator acts
    // component-wise. Includes 1D (n_comp == 1), i.e. the VectorField<1> path.
    template <std::size_t dim>
    void check_diffusion_exact_vector()
    {
        const std::size_t level = 3;
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_vector_field<double, dim>("u", mesh);

        // component c: u_c(x) = sum_d (c+1)(d+1) x_d^2
        auto q = [](std::size_t c, std::size_t d)
        {
            return static_cast<double>((c + 1) * (d + 1));
        };
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          for (std::size_t c = 0; c < dim; ++c)
                          {
                              double v = 0.;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  v += q(c, d) * cell.center(d) * cell.center(d);
                              }
                              u[cell](c) = v;
                          }
                      });
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> zero;
                                  zero.fill(0.);
                                  return zero;
                              });

        DiffCoeff<dim> K;
        for (std::size_t d = 0; d < dim; ++d)
        {
            K(d) = static_cast<double>(d + 1);
        }
        // result_c = -sum_d K_d * 2 q(c,d)
        std::array<double, dim> expected;
        for (std::size_t c = 0; c < dim; ++c)
        {
            double e = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                e -= K(d) * 2. * q(c, d);
            }
            expected[c] = e;
        }

        auto diff   = make_diffusion_order2<decltype(u)>(K);
        auto result = diff(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              for (std::size_t c = 0; c < dim; ++c)
                              {
                                  EXPECT_NEAR(result[cell](c), expected[c], tol) << "dim=" << dim << " c=" << c;
                              }
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, diffusion_vector_exact_1d)
    {
        check_diffusion_exact_vector<1>();
    }

    TEST(fv_operators, diffusion_vector_exact_2d)
    {
        check_diffusion_exact_vector<2>();
    }

    TEST(fv_operators, diffusion_vector_exact_3d)
    {
        check_diffusion_exact_vector<3>();
    }

    // Vector convection: div(v u_c) = v.grad(u_c) component-wise, exact on linear
    // components.
    template <std::size_t dim>
    void check_convection_exact_vector()
    {
        const std::size_t level = 3;
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_vector_field<double, dim>("u", mesh);

        auto b = [](std::size_t c, std::size_t d)
        {
            return static_cast<double>(c + d + 1);
        };
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          for (std::size_t c = 0; c < dim; ++c)
                          {
                              double v = 0.;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  v += b(c, d) * cell.center(d);
                              }
                              u[cell](c) = v;
                          }
                      });
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> zero;
                                  zero.fill(0.);
                                  return zero;
                              });

        VelocityVector<dim> velocity;
        for (std::size_t d = 0; d < dim; ++d)
        {
            velocity(d) = static_cast<double>(d + 1);
        }

        // Component-wise advection: result_c = v . grad(u_c) = sum_d v_d du_c/dx_d,
        // with du_c/dx_d = b(c, d).
        std::array<double, dim> expected;
        for (std::size_t c = 0; c < dim; ++c)
        {
            double e = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                e += velocity(d) * b(c, d);
            }
            expected[c] = e;
        }

        auto conv   = make_convection_upwind<decltype(u)>(velocity);
        auto result = conv(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              for (std::size_t c = 0; c < dim; ++c)
                              {
                                  EXPECT_NEAR(result[cell](c), expected[c], tol) << "dim=" << dim << " c=" << c;
                              }
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, convection_vector_exact_1d)
    {
        check_convection_exact_vector<1>();
    }

    TEST(fv_operators, convection_vector_exact_2d)
    {
        check_convection_exact_vector<2>();
    }

    // Same as above, but through the *variable-velocity* overload
    // make_convection_upwind(VelocityField&) (the LinearHeterogeneous path used in
    // production, e.g. lid_driven_cavity). The velocity is a constant field, so the
    // face-averaged velocity equals that constant and the expected result matches
    // the constant-velocity case. Exercises the (fixed) diagonal branch of the
    // heterogeneous flux for a genuine vector field.
    template <std::size_t dim>
    void check_convection_variable_velocity_vector()
    {
        const std::size_t level = 3;
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);

        auto w = [](std::size_t d)
        {
            return static_cast<double>(d + 1);
        };
        auto velocity_field = make_vector_field<double, dim>("velocity", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              velocity_field[cell](d) = w(d);
                          }
                      });
        make_bc<Dirichlet<1>>(velocity_field,
                              [&](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> v;
                                  for (std::size_t d = 0; d < dim; ++d)
                                  {
                                      v(d) = w(d);
                                  }
                                  return v;
                              });

        auto b = [](std::size_t c, std::size_t d)
        {
            return static_cast<double>(c + d + 1);
        };
        auto u = make_vector_field<double, dim>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          for (std::size_t c = 0; c < dim; ++c)
                          {
                              double v = 0.;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  v += b(c, d) * cell.center(d);
                              }
                              u[cell](c) = v;
                          }
                      });
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> zero;
                                  zero.fill(0.);
                                  return zero;
                              });

        std::array<double, dim> expected;
        for (std::size_t c = 0; c < dim; ++c)
        {
            double e = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                e += w(d) * b(c, d);
            }
            expected[c] = e;
        }

        auto conv   = make_convection_upwind<decltype(u)>(velocity_field);
        auto result = conv(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              for (std::size_t c = 0; c < dim; ++c)
                              {
                                  EXPECT_NEAR(result[cell](c), expected[c], tol) << "dim=" << dim << " c=" << c;
                              }
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, convection_variable_velocity_vector_2d)
    {
        check_convection_variable_velocity_vector<2>();
    }

    TEST(fv_operators, convection_variable_velocity_vector_3d)
    {
        check_convection_variable_velocity_vector<3>();
    }

    // Variable-velocity convection of a scalar field (the n_comp == 1 branch of the
    // heterogeneous flux).
    template <std::size_t dim>
    void check_convection_variable_velocity_scalar()
    {
        const std::size_t level = 3;
        const std::size_t nx    = 1u << level;

        auto mesh = uniform_mesh<dim>(level);

        auto w = [](std::size_t d)
        {
            return static_cast<double>(d + 1);
        };
        auto velocity_field = make_vector_field<double, dim>("velocity", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              velocity_field[cell](d) = w(d);
                          }
                      });
        make_bc<Dirichlet<1>>(velocity_field,
                              [&](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> v;
                                  for (std::size_t d = 0; d < dim; ++d)
                                  {
                                      v(d) = w(d);
                                  }
                                  return v;
                              });

        std::array<double, dim> b;
        double expected = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            b[d] = static_cast<double>(d + 2);
            expected += w(d) * b[d];
        }
        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double v = 0.;
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              v += b[d] * cell.center(d);
                          }
                          u[cell] = v;
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        auto conv   = make_convection_upwind<decltype(u)>(velocity_field);
        auto result = conv(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              EXPECT_NEAR(result[cell], expected, tol) << "dim=" << dim;
                              ++nb_checked;
                          }
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    TEST(fv_operators, convection_variable_velocity_scalar_1d)
    {
        check_convection_variable_velocity_scalar<1>();
    }

    TEST(fv_operators, convection_variable_velocity_scalar_2d)
    {
        check_convection_variable_velocity_scalar<2>();
    }

    // The interior fluxes of the cells of level 0 are computed, by the linear and the nonlinear schemes.
    // make_convection_upwind() without velocity has the flux u^2.
    TEST(fv_operators, cells_of_level_0)
    {
        const std::size_t nx = 8;
        const Box<double, 1> box({0.}, {static_cast<double>(nx)});
        auto mesh = mra::make_mesh(box, mesh_config<1>().min_level(0).max_level(0).scaling_factor(1.));
        ASSERT_EQ(mesh.cell_length(0), 1.);

        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = cell.center(0) * cell.center(0);
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        const auto diffusion  = make_diffusion_order2<decltype(u)>()(u);
        const auto convection = make_convection_upwind<decltype(u)>(VelocityVector<1>{1.})(u);
        const auto burgers    = make_convection_upwind<decltype(u)>()(u);

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              const double x    = cell.center(0);
                              const double left = (x - 1.) * (x - 1.);
                              EXPECT_NEAR(diffusion[cell], -2., tol);
                              EXPECT_NEAR(convection[cell], x * x - left, tol);
                              EXPECT_NEAR(burgers[cell], x * x * x * x - left * left, tol);
                              ++nb_checked;
                          }
                      });
        EXPECT_EQ(nb_checked, nx - 2);
    }

    TEST(fv_operators, convection_vector_exact_3d)
    {
        check_convection_exact_vector<3>();
    }

    // The schemes built from a constant velocity vector own a copy of it: changing
    // (or destroying) the caller's vector after construction must not change the
    // scheme. The mesh and the boundary condition are sized for WENO5 (stencil 6).
    template <class MakeScheme>
    void check_convection_owns_velocity(MakeScheme make_scheme)
    {
        const std::size_t level = 4;
        auto mesh               = uniform_mesh<1>(level, 6);
        auto u                  = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = std::sin(2 * M_PI * cell.center(0));
                      });
        make_bc<Dirichlet<3>>(u, 0.);

        VelocityVector<1> velocity{1.5};
        auto conv      = make_scheme(u, velocity);
        auto reference = conv(u);

        velocity(0) = 10.;
        auto result = conv(u);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(result[cell], reference[cell]);
                      });
    }

    TEST(fv_operators, convection_upwind_owns_velocity)
    {
        check_convection_owns_velocity(
            [](auto& u, const auto& velocity)
            {
                return make_convection_upwind<std::decay_t<decltype(u)>>(velocity);
            });
    }

    TEST(fv_operators, convection_weno5_owns_velocity)
    {
        check_convection_owns_velocity(
            [](auto& u, const auto& velocity)
            {
                return make_convection_weno5<std::decay_t<decltype(u)>>(velocity);
            });
    }

    // The smooth Rusanov scheme reads the velocity in the ghosts next to each
    // interface, so it must update them before it is applied. The velocity is set
    // in the cells only (NaN in the ghosts): with u = 1 and a constant velocity,
    // div(v u) = 0 everywhere.
    TEST(fv_operators, convection_smooth_rusanov_updates_velocity_ghosts)
    {
        auto mesh = uniform_mesh<1>(4);

        auto u = make_scalar_field<double>("u", mesh, 1.);
        make_bc<Dirichlet<1>>(u, 1.);

        auto velocity = make_vector_field<double, 1>("velocity", mesh);
        velocity.fill(std::numeric_limits<double>::quiet_NaN());
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          velocity[cell] = 1.;
                      });
        make_bc<Dirichlet<1>>(velocity, 1.);

        auto rusanov = make_convection_smooth_rusanov_incompressible<decltype(u)>(velocity);
        auto result  = rusanov(u);

        EXPECT_TRUE(velocity.ghosts_updated());
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_NEAR(result[cell], 0., tol);
                      });
    }

    // Identity returns the field unchanged, everywhere.
    template <std::size_t dim>
    void check_identity_exact()
    {
        const std::size_t level = 3;
        auto mesh               = uniform_mesh<dim>(level);
        auto u                  = make_scalar_field<double>("u", mesh);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double v = 1.;
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              v += static_cast<double>(d + 1) * cell.center(d) * cell.center(d);
                          }
                          u[cell] = v;
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        auto id     = make_identity<decltype(u)>();
        auto result = id(u);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_NEAR(result[cell], u[cell], tol) << "dim=" << dim;
                      });
    }

    TEST(fv_operators, identity_exact_1d)
    {
        check_identity_exact<1>();
    }

    TEST(fv_operators, identity_exact_2d)
    {
        check_identity_exact<2>();
    }

    TEST(fv_operators, identity_exact_3d)
    {
        check_identity_exact<3>();
    }

    // The zero operator returns 0 everywhere, whatever the field.
    template <std::size_t dim>
    void check_zero_operator_exact()
    {
        const std::size_t level = 3;
        auto mesh               = uniform_mesh<dim>(level);
        auto u                  = make_scalar_field<double>("u", mesh);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double v = 1.;
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              v += static_cast<double>(d + 1) * cell.center(d);
                          }
                          u[cell] = v;
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        auto zero   = make_zero_operator<decltype(u)>();
        auto result = zero(u);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_NEAR(result[cell], 0., tol) << "dim=" << dim;
                      });
    }

    TEST(fv_operators, zero_operator_exact_1d)
    {
        check_zero_operator_exact<1>();
    }

    TEST(fv_operators, zero_operator_exact_2d)
    {
        check_zero_operator_exact<2>();
    }

    TEST(fv_operators, zero_operator_exact_3d)
    {
        check_zero_operator_exact<3>();
    }

    // =====================================================================
    //  Convergence order on a smooth solution (uniform refinement)
    // =====================================================================

    namespace
    {
        // Observed order between two errors measured on meshes refined by 2.
        double observed_order(double err_coarse, double err_fine)
        {
            return std::log2(err_coarse / err_fine);
        }
    }

    // Diffusion is a 2nd-order scheme: the truncation error on a smooth field
    // decreases like h^2. We measure -Laplacian of a product of sines and check
    // the slope on interior cells (so the boundary condition plays no role).
    template <std::size_t dim>
    double diffusion_error(std::size_t level)
    {
        const std::size_t nx = 1u << level;
        auto mesh            = uniform_mesh<dim>(level);
        auto u               = make_scalar_field<double>("u", mesh);

        constexpr double k = 2 * M_PI;
        auto exact         = [&](const auto& x)
        {
            double v = 1.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                v *= std::sin(k * x(d));
            }
            return v;
        };
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = exact(cell.center());
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        DiffCoeff<dim> K;
        K.fill(1.);
        auto diff   = make_diffusion_order2<decltype(u)>(K);
        auto result = diff(u);

        // -Laplacian(prod sin) = dim * k^2 * prod sin
        double err = 0.;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 1))
                          {
                              double expected = dim * k * k * exact(cell.center());
                              err             = std::max(err, std::abs(result[cell] - expected));
                          }
                      });
        return test::global_max(err);
    }

    template <std::size_t dim>
    void check_diffusion_convergence()
    {
        double e4 = diffusion_error<dim>(4);
        double e5 = diffusion_error<dim>(5);
        double e6 = diffusion_error<dim>(6);

        double o1 = observed_order(e4, e5);
        double o2 = observed_order(e5, e6);

        EXPECT_NEAR(o1, 2.0, 0.2) << "dim=" << dim << " errors: " << e4 << " " << e5 << " " << e6;
        EXPECT_NEAR(o2, 2.0, 0.2) << "dim=" << dim << " errors: " << e4 << " " << e5 << " " << e6;
    }

    TEST(fv_operators, diffusion_convergence_1d)
    {
        check_diffusion_convergence<1>();
    }

    TEST(fv_operators, diffusion_convergence_2d)
    {
        check_diffusion_convergence<2>();
    }

    // ---------------------------------------------------------------------------
    // Boundary truncation error: the baseline, and a guard against a vacuous test.
    //
    // The convergence tests above deliberately exclude boundary cells, so they say
    // nothing about the boundary closure. Extending them to the boundary does NOT
    // work by dropping the exclusion, for two reasons, both measured here:
    //
    //  1. Their manufactured solution, prod sin(2 pi x), is zero and ANTISYMMETRIC
    //     about every face - and Dirichlet<1> (u_ghost = 2g - u_0) is exactly an odd
    //     reflection, hence exact on it. Including boundary cells then reports order
    //     3 at the boundary, BETTER than the interior's 2, and proves nothing at all.
    //     A vacuous test that looks like a triumph. Do not "fix" the test below by
    //     switching it back to sines.
    //
    //  2. With a solution EVEN about the faces (prod cos(2 pi x)), the boundary
    //     truncation error does not converge: O(1), flat from level 4 to 7. That is
    //     not a bug. This test samples u at cell centres, and Dirichlet<1> reproduces
    //     only degree 1 on point values, so the ghost carries an O(h^2) error
    //     (2(1 - cos(pi h)) ~ pi^2 h^2, hence the plateau at pi^2 in 1D and 2 pi^2
    //     at the 2D corners, where both directions contribute); the operator divides
    //     by h^2, so the local truncation error at a boundary cell is O(1) for any
    //     closure one order below the interior. With point sampling, a higher-order
    //     Dirichlet would converge here; on the cell AVERAGES a finite-volume field
    //     actually stores, the cap asserted in test_bc_ghost_values.cpp keeps the
    //     ghost error at O(h^2) - and this plateau in place - for EVERY Dirichlet
    //     order.
    //
    // Consequence for the acceptance bar: the max-norm operator truncation error is
    // the WRONG functional to extend to the boundary. A mesh-independent boundary
    // convergence statement needs a SOLUTION error (solve, then measure
    // ||u_h - u||), where an O(1) truncation confined to O(N^(d-1)) cells still
    // leaves the solution convergent. That needs an elliptic solve and is not
    // covered here.
    //
    // What is asserted below is today's baseline. When the boundary closure improves,
    // this test must be updated, and that update is the evidence of the improvement.
    // ---------------------------------------------------------------------------
    namespace
    {
        template <class Cell>
        bool touches_boundary(const Cell& cell, std::size_t nb_cells_per_dir)
        {
            const auto nx = static_cast<long long>(nb_cells_per_dir);
            for (std::size_t d = 0; d < Cell::dim; ++d)
            {
                const auto i = static_cast<long long>(cell.indices[d]);
                if (i == 0 || i == nx - 1)
                {
                    return true;
                }
            }
            return false;
        }

        // Max truncation error of -Laplacian over the boundary-touching cells of a
        // uniform mesh with `nx` cells per direction, for u = exact, a product of
        // sines or cosines of wavenumber `k` (so -Laplacian u = dim k^2 u).
        template <class Field, class Exact>
        double max_boundary_truncation_error(Field& u, const Exact& exact, double k, std::size_t nx)
        {
            static constexpr std::size_t dim = Field::dim;

            DiffCoeff<dim> K;
            K.fill(1.);
            auto diff   = make_diffusion_order2<Field>(K);
            auto result = diff(u);

            double err = 0.;
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              if (touches_boundary(cell, nx))
                              {
                                  const double expected = dim * k * k * exact(cell.center());
                                  err                   = std::max(err, std::abs(result[cell] - expected));
                              }
                          });
            return test::global_max(err);
        }

        // Max truncation error of -Laplacian over boundary-touching cells only, for a
        // manufactured solution that is even about every face. The ghost relation
        // u_ghost = 2g - u_0 reproduces the odd part of u - g about the face exactly
        // and errs by twice its even part at the first cell centre; an even solution
        // makes that error leading-order instead of accidentally zero.
        template <std::size_t dim>
        double boundary_diffusion_error(std::size_t level)
        {
            const std::size_t nx = 1u << level;
            auto mesh            = uniform_mesh<dim>(level);
            auto u               = make_scalar_field<double>("u", mesh);

            constexpr double k = 2 * M_PI;
            auto exact         = [&](const auto& x)
            {
                double v = 1.;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    v *= std::cos(k * x(d));
                }
                return v;
            };
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              u[cell] = exact(cell.center());
                          });

            // cos is nonzero on the faces and varies along them, so the Dirichlet datum
            // is a function of position, not a constant.
            using cell_t   = typename decltype(u)::cell_t;
            using coords_t = typename cell_t::coords_t;
            make_bc<Dirichlet<1>>(u,
                                  [exact](const auto&, const cell_t&, const coords_t& c)
                                  {
                                      return exact(c);
                                  });

            return max_boundary_truncation_error(u, exact, k, nx);
        }

        template <std::size_t dim>
        void check_boundary_truncation_does_not_converge()
        {
            const double e5 = boundary_diffusion_error<dim>(5);
            const double e6 = boundary_diffusion_error<dim>(6);
            const double e7 = boundary_diffusion_error<dim>(7);

            // O(1): the error must not be shrinking towards zero.
            EXPECT_GT(e7, 1.0) << "dim=" << dim << " errors: " << e5 << " " << e6 << " " << e7;

            // And it must be flat: an observed order well below the interior's 2. If this
            // ever exceeds 0.5, the boundary closure has changed and the comment block
            // above, plus the acceptance bar it describes, need revisiting.
            EXPECT_LT(observed_order(e5, e6), 0.5) << "dim=" << dim << " errors: " << e5 << " " << e6 << " " << e7;
            EXPECT_LT(observed_order(e6, e7), 0.5) << "dim=" << dim << " errors: " << e5 << " " << e6 << " " << e7;
        }
    }

    TEST(fv_operators, boundary_truncation_baseline_1d)
    {
        check_boundary_truncation_does_not_converge<1>();
    }

    TEST(fv_operators, boundary_truncation_baseline_2d)
    {
        check_boundary_truncation_does_not_converge<2>();
    }

    // The same measurement with the antisymmetric solution of the convergence tests
    // above, kept as an executable warning: the boundary appears to be order 3 there.
    // Antisymmetry pays twice: Dirichlet<1> is an odd reflection, so the ghost is
    // EXACT and the boundary cell is left with the plain interior truncation
    // -(h^2/12) u'''' + O(h^4); and u'''' ~ sin(2 pi x) vanishes at the faces, so
    // that term is O(h) on a boundary cell - h^2 * h = order 3. This is what a
    // naively lifted interior restriction would report. If this test ever fails, the
    // odd-reflection coincidence has gone, and the trap it documents is no longer a
    // trap.
    namespace
    {
        template <std::size_t dim>
        double boundary_diffusion_error_antisymmetric(std::size_t level)
        {
            const std::size_t nx = 1u << level;
            auto mesh            = uniform_mesh<dim>(level);
            auto u               = make_scalar_field<double>("u", mesh);

            constexpr double k = 2 * M_PI;
            auto exact         = [&](const auto& x)
            {
                double v = 1.;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    v *= std::sin(k * x(d));
                }
                return v;
            };
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              u[cell] = exact(cell.center());
                          });
            make_bc<Dirichlet<1>>(u, 0.);

            return max_boundary_truncation_error(u, exact, k, nx);
        }
    }

    TEST(fv_operators, boundary_truncation_antisymmetric_solution_is_vacuous)
    {
        const double e5 = boundary_diffusion_error_antisymmetric<1>(5);
        const double e6 = boundary_diffusion_error_antisymmetric<1>(6);
        const double e7 = boundary_diffusion_error_antisymmetric<1>(7);

        // Order 3 at the boundary, above the interior's 2, on a solution the boundary
        // condition happens to be exact on. Measuring the closure this way is vacuous.
        EXPECT_NEAR(observed_order(e5, e6), 3.0, 0.3) << "errors: " << e5 << " " << e6 << " " << e7;
        EXPECT_NEAR(observed_order(e6, e7), 3.0, 0.3) << "errors: " << e5 << " " << e6 << " " << e7;
    }

    // WENO5 convection is 5th-order accurate on a smooth solution. We advect a
    // sine wave with a constant positive velocity and check the slope of the
    // error on interior cells (stencil half-width 3).
    double weno5_error_1d(std::size_t level)
    {
        const std::size_t nx = 1u << level;
        auto mesh            = uniform_mesh<1>(level, 6);
        auto u               = make_scalar_field<double>("u", mesh);

        constexpr double k = 2 * M_PI;
        auto exact         = [&](double x)
        {
            return std::sin(k * x);
        };
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = exact(cell.center(0));
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        VelocityVector<1> velocity;
        velocity(0) = 1.5;
        auto conv   = make_convection_weno5<decltype(u)>(velocity);
        auto result = conv(u);

        // v du/dx = v * k * cos(k x)
        double err = 0.;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (is_interior(cell, nx, 3))
                          {
                              double expected = velocity(0) * k * std::cos(k * cell.center(0));
                              err             = std::max(err, std::abs(result[cell] - expected));
                          }
                      });
        return test::global_max(err);
    }

    TEST(fv_operators, weno5_convergence_1d)
    {
        double e4 = weno5_error_1d(4);
        double e5 = weno5_error_1d(5);
        double e6 = weno5_error_1d(6);

        double o1 = observed_order(e4, e5);
        double o2 = observed_order(e5, e6);

        // WENO5 reaches 5th order on this smooth monotone-in-pieces solution; the
        // order can dip near the extrema, so we only require clearly above 4.
        EXPECT_GT(o1, 4.0) << "errors: " << e4 << " " << e5 << " " << e6;
        EXPECT_GT(o2, 4.0) << "errors: " << e4 << " " << e5 << " " << e6;
    }

    // =====================================================================
    //  Level-jump mesh (hand-built) : conservation and interface fluxes
    // =====================================================================
    //
    // This is the case that no demo checks in a verifiable way: a 2D mesh with a
    // coarse left half (level L) and a fine right half (level L+1), sharing a
    // vertical level-jump interface at x = 1/2. On such a mesh the schemes must:
    //   - return exactly 0 for every operator on a constant field
    //     (conservation: the fluxes cancel, including across the jump);
    //   - stay exact for a linear field where the operator is exact on a uniform
    //     mesh (upwind convection, gradient, divergence, and the null diffusion).

    namespace
    {
        constexpr std::size_t coarse_level = 3;
        constexpr std::size_t fine_level   = 4;

        // Coarse left half (x in [0,1/2]) at coarse_level, fine right half
        // (x in [1/2,1]) at fine_level, full extent in y. Unit box [0,1]^2.
        auto two_level_mesh_2d()
        {
            constexpr std::size_t dim = 2;
            auto cfg                  = mesh_config<dim>().min_level(coarse_level).max_level(fine_level);
            using Mesh                = decltype(mra::make_empty_mesh(cfg));
            using cl_t                = typename Mesh::cl_type;

            const int nc = 1 << coarse_level; // 8
            const int nf = 1 << fine_level;   // 16

            cl_t cl;
            for (int y = 0; y < nc; ++y)
            {
                cl[coarse_level][{y}].add_interval({0, nc / 2}); // x-index 0..3
            }
            for (int y = 0; y < nf; ++y)
            {
                cl[fine_level][{y}].add_interval({nf / 2, nf}); // x-index 8..15
            }
            return mra::make_mesh(cl, cfg);
        }

        // A cell touches the outer domain boundary if, at its own level, one of its
        // indices is the first or last cell of the unit box. Those cells depend on
        // the boundary condition and are excluded from the linear-field checks.
        template <class Cell>
        bool touches_domain_boundary(const Cell& cell)
        {
            const auto n = static_cast<long long>(1u << cell.level);
            for (std::size_t d = 0; d < Cell::dim; ++d)
            {
                const auto i = static_cast<long long>(cell.indices[d]);
                if (i == 0 || i == n - 1)
                {
                    return true;
                }
            }
            return false;
        }
    }

    // Conservation: every operator vanishes on a constant field, everywhere
    // (including the level-jump interface and the boundary, since the Dirichlet
    // value matches the constant).
    TEST(fv_operators, level_jump_constant_conservation)
    {
        SKIP_IF_DISTRIBUTED("the mesh is built from a cell list given whole to every process");

        constexpr double c = 2.5;

        auto mesh = two_level_mesh_2d();

        auto scalar = make_scalar_field<double>("s", mesh);
        scalar.fill(c);
        make_bc<Dirichlet<1>>(scalar, c);

        auto vec = make_vector_field<double, 2>("v", mesh);
        vec.fill(c);
        make_bc<Dirichlet<1>>(vec, c, c);

        DiffCoeff<2> K;
        K.fill(1.);
        VelocityVector<2> velocity = {1., 2.};

        auto diff = make_diffusion_order2<decltype(scalar)>(K);
        auto conv = make_convection_upwind<decltype(scalar)>(velocity);
        auto grad = make_gradient_order2<decltype(scalar)>();
        auto div  = make_divergence_order2<decltype(vec)>();

        auto rd = diff(scalar);
        auto rc = conv(scalar);
        auto rg = grad(scalar);
        auto rv = div(vec);

        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_NEAR(rd[cell], 0., tol) << "diffusion, level " << cell.level;
                          EXPECT_NEAR(rc[cell], 0., tol) << "convection, level " << cell.level;
                          EXPECT_NEAR(rg[cell](0), 0., tol) << "gradient x";
                          EXPECT_NEAR(rg[cell](1), 0., tol) << "gradient y";
                          EXPECT_NEAR(rv[cell], 0., tol) << "divergence, level " << cell.level;
                      });
    }

    // Interface fluxes: on a linear field the *central-flux* operators stay exact
    // across the level jump (the ghost cells filled by projection/prediction
    // reproduce a linear field exactly, and the averaged face flux is exact for a
    // linear field). This covers gradient, divergence, and the null diffusion.
    //
    // Upwind convection is deliberately NOT checked here: at a level jump the
    // finer-side flux is evaluated at the fine face position (x_face - h_fine/2),
    // shifted from the coarse cell center, so the one-sided upwind difference is
    // no longer exact for a linear field (upwind is only 1st order there). Its
    // level-jump behaviour is still covered by the constant-field conservation
    // test above.
    //
    // Boundary-touching cells are excluded (BC-dependent).
    TEST(fv_operators, level_jump_linear_exactness)
    {
        SKIP_IF_DISTRIBUTED("the mesh is built from a cell list given whole to every process");

        // u(x,y) = a x + b y + c   (scalar) ; components share the same shape.
        constexpr double a = 3., b = -2., c = 1.;

        auto mesh = two_level_mesh_2d();

        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = a * cell.center(0) + b * cell.center(1) + c;
                      });
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto& coord)
                              {
                                  return a * coord[0] + b * coord[1] + c;
                              });

        auto vecf = make_vector_field<double, 2>("uv", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          vecf[cell](0) = a * cell.center(0) + b * cell.center(1) + c;
                          vecf[cell](1) = b * cell.center(0) + a * cell.center(1) - c;
                      });
        make_bc<Dirichlet<1>>(vecf,
                              [](const auto&, const auto&, const auto& coord)
                              {
                                  Array<double, 2> v;
                                  v(0) = a * coord[0] + b * coord[1] + c;
                                  v(1) = b * coord[0] + a * coord[1] - c;
                                  return v;
                              });

        auto diff = make_diffusion_order2<decltype(u)>(DiffCoeff<2>{1., 1.});
        auto grad = make_gradient_order2<decltype(u)>();
        auto div  = make_divergence_order2<decltype(vecf)>();

        auto rd = diff(u);
        auto rg = grad(u);
        auto rv = div(vecf);

        const double div_expected = a + a; // du0/dx + du1/dy = a + a

        std::size_t nb_checked = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          if (touches_domain_boundary(cell))
                          {
                              return;
                          }
                          EXPECT_NEAR(rd[cell], 0., 1e-9) << "diffusion(linear), level " << cell.level;
                          EXPECT_NEAR(rg[cell](0), a, 1e-9) << "gradient x, level " << cell.level;
                          EXPECT_NEAR(rg[cell](1), b, 1e-9) << "gradient y, level " << cell.level;
                          EXPECT_NEAR(rv[cell], div_expected, 1e-9) << "divergence, level " << cell.level;
                          ++nb_checked;
                      });
        EXPECT_GT(nb_checked, 0u);
    }

    // =====================================================================
    //  AMR mesh with three consecutive levels
    // =====================================================================
    //
    // 1D AMR mesh on [0,1]: [0,1/4] at level 2, [1/4,1/2] at level 3, [1/2,1] at
    // level 4. The AMR mesh stores its projection cells with its own convention,
    // so the operator must fill the ghosts with the AMR ghost update: the leaves
    // keep their values, the level-2 ghosts covered by finer cells hold the mean
    // of their children, and the Burgers flux of the tutorial stays conservative.
    TEST(fv_operators, amr_three_levels_burgers_conservation)
    {
        auto cfg = mesh_config<1>().min_level(2).max_level(4);
        CellList<1> cl;
        cl[2][{}].add_interval({0, 1});
        cl[3][{}].add_interval({2, 4});
        cl[4][{}].add_interval({8, 16});
        auto mesh = amr::make_mesh(CellArray<1>(cl), cfg);

        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u[cell] = 1. + 0.5 * std::sin(2. * M_PI * cell.center(0)); // positive: the upwind flux takes the left value
                      });
        make_bc<Neumann<1>>(u, 0.);

        auto leaves = make_scalar_field<double>("leaves", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          leaves[cell] = u[cell];
                      });

        auto conv = 0.5 * make_convection_upwind<decltype(u)>();
        auto r    = make_scalar_field<double>("r", mesh);
        r         = conv(u);

        double sum = 0;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(u[cell], leaves[cell]) << "leaf overwritten at level " << cell.level << ", index " << cell.indices[0];
                          sum += r[cell] * cell.length;
                      });

        // Neumann: each boundary ghost holds the value of its boundary cell
        const double u_first = u(2, Interval<int>{0, 1})[0];
        const double u_last  = u(4, Interval<int>{15, 16})[0];
        EXPECT_NEAR(sum, 0.5 * (u_last * u_last - u_first * u_first), 1e-14);

        auto mean = [&](std::size_t level, int i)
        {
            return 0.5 * (u(level + 1, Interval<int>{2 * i, 2 * i + 1})[0] + u(level + 1, Interval<int>{2 * i + 1, 2 * i + 2})[0]);
        };
        EXPECT_NEAR(u(3, Interval<int>{4, 5})[0], mean(3, 4), 1e-14);
        EXPECT_NEAR(u(2, Interval<int>{1, 2})[0], mean(2, 1), 1e-14);
        EXPECT_NEAR(u(2, Interval<int>{2, 3})[0], mean(2, 2), 1e-14);
    }

#ifdef SAMURAI_WITH_PETSC
    // =====================================================================
    //  Explicit / implicit consistency (PETSc)
    // =====================================================================
    //
    // Every operator has two consumers: the explicit application op(u) and the
    // matrix assembled by petsc/. On interior cells (whose stencil never reaches a
    // ghost, so no boundary-condition folding takes place) the matrix-vector
    // product A*u must reproduce op(u) to round-off. This covers scalar and vector
    // operators (rectangular ones too, e.g. divergence), validating the assembly's
    // scalar/matrix coefficient handling on the same footing as the explicit path.

    namespace
    {
        // op(u) (explicit) vs A*u (assembled), compared on interior cells for every
        // output component. `u` must already carry a boundary condition.
        //
        // The explicit result is snapshotted into a plain std::vector before the
        // matrix is applied, so the comparison holds no matter how fields copy.
        template <class Scheme, class InputField>
        void expect_explicit_matches_implicit(Scheme& scheme, InputField& u, std::size_t nx, std::size_t half_width)
        {
            auto expl         = scheme(u); // explicit; also fills u's ghosts through the BC
            using out_field_t = decltype(expl);

            std::vector<double> explicit_values;
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              if (is_interior(cell, nx, half_width))
                              {
                                  if constexpr (scalar_field<out_field_t>)
                                  {
                                      explicit_values.push_back(expl[cell]);
                                  }
                                  else
                                  {
                                      for (std::size_t c = 0; c < out_field_t::n_comp; ++c)
                                      {
                                          explicit_values.push_back(expl[cell](c));
                                      }
                                  }
                              }
                          });

            auto impl = expl; // same (output) field type; receives A*u
            impl.fill(0.);

            auto assembly = petsc::make_assembly(scheme);
            assembly.set_unknown(u);
            Mat A;
            assembly.create_matrix(A);
            assembly.assemble_matrix(A);

            // The assembly lays the vectors out like the matrix: under MPI, they hold the owned cells only.
            Vec x = assembly.create_solution_vector(u); // input unknowns (columns)
            Vec y = assembly.create_rhs_vector(impl);   // output values (rows)
            MatMult(A, x, y);
            assembly.copy_rhs(y, impl);

            auto is_owned = [&]([[maybe_unused]] const auto& cell)
            {
#ifdef SAMURAI_WITH_MPI
                return u.mesh().cell_ownership().owner_rank[static_cast<std::size_t>(cell.index)] == mpi::communicator().rank();
#else
                return true;
#endif
            };

            std::size_t k          = 0;
            std::size_t nb_checked = 0;
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              if (!is_interior(cell, nx, half_width))
                              {
                                  return;
                              }
                              if (!is_owned(cell)) // checked by the rank that owns it
                              {
                                  k += out_field_t::n_comp;
                                  return;
                              }
                              if constexpr (scalar_field<out_field_t>)
                              {
                                  EXPECT_NEAR(impl[cell], explicit_values[k++], 1e-10);
                              }
                              else
                              {
                                  for (std::size_t c = 0; c < out_field_t::n_comp; ++c)
                                  {
                                      EXPECT_NEAR(impl[cell](c), explicit_values[k++], 1e-10) << "c=" << c;
                                  }
                              }
                              ++nb_checked;
                          });
            EXPECT_GT(nb_checked, 0u);

            VecDestroy(&x);
            VecDestroy(&y);
            MatDestroy(&A);
        }
    }

    TEST(fv_operators, explicit_vs_implicit_diffusion)
    {
        constexpr std::size_t dim = 2;
        const std::size_t level   = 4;
        const std::size_t nx      = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          auto x  = cell.center();
                          u[cell] = x(0) * x(0) + 2 * x(1) * x(1) + x(0) * x(1) + 0.5;
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        DiffCoeff<dim> K;
        K.fill(1.);
        auto diff = make_diffusion_order2<decltype(u)>(K);
        expect_explicit_matches_implicit(diff, u, nx, 1);
    }

    TEST(fv_operators, explicit_vs_implicit_diffusion_vector)
    {
        constexpr std::size_t dim = 2;
        const std::size_t level   = 4;
        const std::size_t nx      = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_vector_field<double, dim>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          auto x = cell.center();
                          for (std::size_t c = 0; c < dim; ++c)
                          {
                              u[cell](c) = static_cast<double>(c + 1) * x(0) * x(0) + x(1) * x(1) + static_cast<double>(c) * x(0) * x(1);
                          }
                      });
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> zero;
                                  zero.fill(0.);
                                  return zero;
                              });

        DiffCoeff<dim> K;
        K.fill(1.);
        auto diff = make_diffusion_order2<decltype(u)>(K);
        expect_explicit_matches_implicit(diff, u, nx, 1);
    }

    TEST(fv_operators, explicit_vs_implicit_divergence)
    {
        constexpr std::size_t dim = 2;
        const std::size_t level   = 4;
        const std::size_t nx      = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_vector_field<double, dim>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          auto x = cell.center();
                          for (std::size_t c = 0; c < dim; ++c)
                          {
                              u[cell](c) = static_cast<double>(c + 1) * x(0) + static_cast<double>(c + 2) * x(1);
                          }
                      });
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> zero;
                                  zero.fill(0.);
                                  return zero;
                              });

        auto div = make_divergence_order2<decltype(u)>();
        expect_explicit_matches_implicit(div, u, nx, 1);
    }

    TEST(fv_operators, explicit_vs_implicit_convection)
    {
        constexpr std::size_t dim = 2;
        const std::size_t level   = 4;
        const std::size_t nx      = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          auto x  = cell.center();
                          u[cell] = 2 * x(0) + 3 * x(1) + 0.5;
                      });
        make_bc<Dirichlet<1>>(u, 0.);

        VelocityVector<dim> velocity = {1., 2.};
        auto conv                    = make_convection_upwind<decltype(u)>(velocity);
        expect_explicit_matches_implicit(conv, u, nx, 1);
    }

    TEST(fv_operators, explicit_vs_implicit_convection_vector)
    {
        constexpr std::size_t dim = 2;
        const std::size_t level   = 4;
        const std::size_t nx      = 1u << level;

        auto mesh = uniform_mesh<dim>(level);
        auto u    = make_vector_field<double, dim>("u", mesh);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          auto x = cell.center();
                          for (std::size_t c = 0; c < dim; ++c)
                          {
                              u[cell](c) = static_cast<double>(c + 1) * x(0) + static_cast<double>(c + 2) * x(1);
                          }
                      });
        make_bc<Dirichlet<1>>(u,
                              [](const auto&, const auto&, const auto&)
                              {
                                  Array<double, dim> zero;
                                  zero.fill(0.);
                                  return zero;
                              });

        VelocityVector<dim> velocity = {1., 2.};
        auto conv                    = make_convection_upwind<decltype(u)>(velocity);
        expect_explicit_matches_implicit(conv, u, nx, 1);
    }

    // Implicit solve of a non-linear local scheme on a scalar field: one small
    // Newton solve per cell, whose Jacobian is a scalar.
    TEST(fv_operators, implicit_nonlinear_local_scheme_scalar)
    {
        auto mesh = uniform_mesh<1>(4);
        auto u    = make_scalar_field<double>("u",
                                           mesh,
                                           [](const auto& x)
                                           {
                                               return 0.5 + 0.3 * std::sin(2 * M_PI * x(0));
                                           });
        auto unp1 = make_scalar_field<double>("unp1", mesh, 0.5);
        make_bc<Neumann<1>>(u);
        make_bc<Neumann<1>>(unp1);

        const double k  = 10;
        const double dt = 0.01;

        using cfg  = LocalCellSchemeConfig<SchemeType::NonLinear, decltype(u), decltype(u)>;
        auto react = make_cell_based_scheme<cfg>();
        react.set_scheme_function(
            [&](SchemeValue<cfg>& value, const auto& cell, const auto& field)
            {
                auto v = field[cell];
                value  = k * v * v * (1 - v);
            });
        react.set_jacobian_function(
            [&](JacobianMatrix<cfg>& jac, const auto& cell, const auto& field)
            {
                auto v = field[cell];
                jac    = k * (2 * v * (1 - v) - v * v);
            });

        auto id     = make_identity<decltype(u)>();
        auto solver = petsc::make_solver(id - dt * react);
        solver.set_unknown(unp1);
        solver.solve(u);

        // unp1 - dt * react(unp1) = u in every cell
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          double v = unp1[cell];
                          EXPECT_NEAR(v - dt * k * v * v * (1 - v), u[cell], 1e-8);
                      });
    }

    // A non-linear scheme on a star stencil of radius 1 whose scheme and Jacobian
    // functions take the concrete field type (not `const auto&`), solved implicitly.
    TEST(fv_operators, implicit_nonlinear_star_stencil_concrete_field_type)
    {
        constexpr std::size_t dim = 1;
        auto mesh                 = uniform_mesh<dim>(4);
        auto u                    = make_scalar_field<double>("u",
                                           mesh,
                                           [](const auto& x)
                                           {
                                               return 1. + 0.5 * std::sin(2 * M_PI * x(0));
                                           });
        auto unp1                 = make_scalar_field<double>("unp1", mesh, 1.);
        make_bc<Neumann<1>>(u);
        make_bc<Neumann<1>>(unp1);
        using field_t = decltype(u);

        // N(u) = -Laplacian(u^2)
        using cfg   = StarStencilSchemeConfig<SchemeType::NonLinear, 1, field_t, field_t>;
        auto N      = make_cell_based_scheme<cfg>();
        N.stencil() = star_stencil<dim, 1>();
        N.set_scheme_function(
            [](SchemeValue<cfg>& value, const StencilCells<cfg>& cells, const field_t& field)
            {
                double h = cells[1].length;
                value    = (2 * field[cells[1]] * field[cells[1]] - field[cells[0]] * field[cells[0]] - field[cells[2]] * field[cells[2]])
                      / (h * h);
            });
        N.set_jacobian_function(
            [](StencilJacobian<cfg>& jac, const StencilCells<cfg>& cells, const field_t& field)
            {
                double h = cells[1].length;
                jac[0]   = -2 * field[cells[0]] / (h * h);
                jac[1]   = 4 * field[cells[1]] / (h * h);
                jac[2]   = -2 * field[cells[2]] / (h * h);
            });

        const double dt = 1e-3;
        auto id         = make_identity<field_t>();
        auto solver     = petsc::make_solver(id + dt * N);
        solver.set_unknown(unp1);
        solver.solve(u);

        // unp1 + dt * N(unp1) = u in every cell
        auto N_unp1 = N(unp1);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_NEAR(unp1[cell] + dt * N_unp1[cell], u[cell], 1e-8);
                      });
    }
#endif
}
