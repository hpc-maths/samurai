// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/field.hpp>
#include <samurai/arguments.hpp>
#include <samurai/mr/config.hpp>
#include <samurai/schemes/fd/advection.hpp>
#include <samurai/schemes/fd/diffusion.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>
#include <samurai/schemes/fd/point_scheme.hpp>

namespace samurai::fd
{
    namespace
    {
        using id_t = PointMeshId;

        // level 3 resolves x <= 1/2, level 2 the rest of [0, 1]^2: the
        // operators run on both levels and read ghosts across the jump.
        CellArray<2> two_level_points()
        {
            CellList<2> real;
            for (int j = 0; j <= 8; ++j)
            {
                real[3][{j}].add_interval({0, 5});
            }
            for (int j = 0; j <= 4; ++j)
            {
                real[2][{j}].add_interval({3, 5});
            }
            return {real};
        }

        using Mesh2d = PointMesh<PointMeshConfig<2, 2, 1>>;
        const Box<double, 2> unit_2d({0., 0.}, {1., 1.});

        // Integrates du/dt = -sign * op(u) with explicit Euler or, when
        // `rk3`, the strong-stability-preserving Runge-Kutta method of order
        // 3, with exact(x, t) on the boundary points of op, adapting the mesh
        // at every step when epsilon > 0. Returns the final field.
        template <class Mesh, class Op, class Exact>
        auto evolve(Mesh& mesh, const Op& op, double sign, double dt, std::size_t n_steps, double epsilon, Exact&& exact, bool rk3 = false)
        {
            auto u    = make_scalar_field<double>("u", mesh);
            auto u1   = make_scalar_field<double>("u1", mesh);
            auto u2   = make_scalar_field<double>("u2", mesh);
            auto unp1 = make_scalar_field<double>("unp1", mesh);
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = exact(cell.corner(), 0.);
                          });
            auto MRadaptation = make_MRAdapt(u);
            auto mra_config   = samurai::mra_config().epsilon(epsilon);
            const auto at     = [&](double t)
            {
                return [&, t](const auto& x)
                {
                    return exact(x, t);
                };
            };

            double t = 0;
            for (std::size_t n = 0; n < n_steps; ++n)
            {
                if (epsilon > 0)
                {
                    MRadaptation(mra_config);
                }
                impose_dirichlet(u, op, at(t));
                unp1.resize();
                if (rk3)
                {
                    u1.resize();
                    u2.resize();
                    u1 = u - sign * dt * op(u);
                    impose_dirichlet(u1, op, at(t + dt));
                    u2 = 0.75 * u + 0.25 * (u1 - sign * dt * op(u1));
                    impose_dirichlet(u2, op, at(t + 0.5 * dt));
                    unp1 = (1. / 3.) * u + (2. / 3.) * (u2 - sign * dt * op(u2));
                }
                else
                {
                    unp1 = u - sign * dt * op(u);
                }
                t += dt;
                impose_dirichlet(unp1, op, at(t));
                std::swap(u.array(), unp1.array());
            }
            update_ghosts(u);
            return u;
        }

        template <class Field, class Exact>
        void expect_exact(const Field& u, double t, Exact&& exact)
        {
            for_each_cell(u.mesh()[id_t::cells],
                          [&](const auto& cell)
                          {
                              EXPECT_NEAR(u[cell], exact(cell.corner(), t), 1e-12) << "level " << cell.level << " at " << cell.corner();
                          });
        }
    }

    TEST(point_schemes, upwind_boundary_is_the_inflow_boundary)
    {
        const Mesh2d mesh(unit_2d, 2, 2);
        auto u          = make_scalar_field<double>("u", mesh, 0.);
        const auto conv = make_upwind(std::array<double, 2>{1., -0.5});

        // a = (1, -0.5): inflow on x = 0 and y = 1
        impose_dirichlet(u,
                         conv,
                         [](const auto&)
                         {
                             return 1.;
                         });
        std::size_t n_inflow = 0;
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          const bool inflow = cell.corner(0) == 0. || cell.corner(1) == 1.;
                          EXPECT_EQ(u[cell], inflow ? 1. : 0.) << cell.corner();
                          n_inflow += inflow ? 1 : 0;
                      });
        EXPECT_EQ(n_inflow, 5u + 5u - 1u);
    }

    TEST(point_schemes, upwind_advects_an_affine_profile_exactly_across_level_jumps)
    {
        Mesh2d mesh(unit_2d, 2, 3, two_level_points());
        ASSERT_FALSE(mesh[id_t::predicted][3].empty());

        const std::array<double, 2> a{1., 0.5};
        const auto exact = [&](const auto& x, double t)
        {
            return 1. + 2. * (x[0] - a[0] * t) - 3. * (x[1] - a[1] * t);
        };
        const auto u = evolve(mesh, make_upwind(a), 1., 0.02, 10, 0., exact);
        expect_exact(u, 0.2, exact);
    }

    TEST(point_schemes, third_order_upwind_is_exact_on_a_cubic_across_level_jumps)
    {
        // The order-3 upwind scheme and the cubic prediction (s = 2) are both
        // exact on cubics, so a . grad u is exact at every interior point,
        // including those whose stencil reads predicted ghosts.
        PointMesh<PointMeshConfig<2, 2, 2>> mesh(unit_2d, 2, 3, two_level_points());
        ASSERT_FALSE(mesh[id_t::predicted][3].empty());
        const std::array<double, 2> a{1., -0.5};
        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          const auto x = cell.corner();
                          u[cell]      = x[0] * x[0] * x[0] - 2. * x[0] * x[1] * x[1] + x[1];
                      });
        const auto conv   = make_upwind<3>(a);
        const auto result = conv(u);

        std::size_t n_interior = 0;
        for (std::size_t level = 2; level <= 3; ++level)
        {
            const typename decltype(mesh)::lca_type interior(intersection(mesh[id_t::cells][level], conv.interior(mesh, level)),
                                                             mesh.origin_point(),
                                                             mesh.scaling_factor());
            // this set has its own numbering: read the values by coordinates
            const double h = mesh.cell_length(level);
            for_each_interval(interior,
                              [&](std::size_t, const auto& i, const auto& index)
                              {
                                  const auto values = result(level, i, index);
                                  for (auto k = i.start; k < i.end; ++k)
                                  {
                                      const double x = h * k;
                                      const double y = h * index[0];
                                      // a . grad(x^3 - 2 x y^2 + y)
                                      const double expected = a[0] * (3. * x * x - 2. * y * y) + a[1] * (-4. * x * y + 1.);
                                      EXPECT_NEAR(values(k - i.start), expected, 1e-10) << "level " << level << " at " << x << ", " << y;
                                      ++n_interior;
                                  }
                              });
        }
        EXPECT_GT(n_interior, 0u);
    }

    TEST(point_schemes, laplacian_diffuses_a_quadratic_exactly_across_level_jumps)
    {
        Mesh2d mesh(unit_2d, 2, 3, two_level_points());
        constexpr double nu = 0.1;
        // x^2 + y^2 + 4 nu t solves the heat equation; the centred Laplacian,
        // explicit Euler and the cubic prediction are all exact on it.
        const auto exact = [](const auto& x, double t)
        {
            return x[0] * x[0] + x[1] * x[1] + 4. * nu * t;
        };
        const auto lap = make_laplacian<2>();
        auto u         = make_scalar_field<double>("u", mesh);
        auto unp1      = make_scalar_field<double>("unp1", mesh);
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          u[cell] = exact(cell.corner(), 0.);
                      });
        const double dt = 0.01;
        double t        = 0;
        for (int n = 0; n < 10; ++n)
        {
            unp1 = u + nu * dt * lap(u);
            t += dt;
            impose_dirichlet(unp1,
                             lap,
                             [&](const auto& x)
                             {
                                 return exact(x, t);
                             });
            std::swap(u.array(), unp1.array());
        }
        expect_exact(u, t, exact);
    }

    TEST(point_schemes, a_user_kernel_reads_its_whole_stencil_across_level_jumps)
    {
        // the mixed derivative d2u/dxdy reads the diagonal neighbours, which
        // the box footprint of the mesh provides
        Mesh2d mesh(unit_2d, 2, 3, two_level_points());
        const Stencil<4, 2> stencil{
            {1,  1 },
            {-1, -1},
            {1,  -1},
            {-1, 1 }
        };
        const auto dxy = make_point_scheme("dxy",
                                           stencil,
                                           [](auto& out, const auto& u, double h)
                                           {
                                               out = (u[0] + u[1] - u[2] - u[3]) / (4. * h * h);
                                           });

        auto u = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          const auto x = cell.corner();
                          u[cell]      = x[0] * x[1] + x[0] * x[0] * x[1];
                      });
        const auto result = dxy(u);
        // d2/dxdy (x y + x^2 y) = 1 + 2x, and the centred formula is exact on it
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          const auto x        = cell.corner();
                          const bool interior = x[0] > 0. && x[0] < 1. && x[1] > 0. && x[1] < 1.;
                          EXPECT_NEAR(result[cell], interior ? 1. + 2. * x[0] : 0., 1e-10) << "level " << cell.level << " at " << x;
                      });
    }

    TEST(point_schemes, a_stencil_wider_than_the_mesh_is_refused)
    {
        Mesh2d mesh(unit_2d, 2, 2);
        auto u            = make_scalar_field<double>("u", mesh, 0.);
        const auto second = make_point_scheme("wide",
                                              star_stencil<2, 2>(),
                                              [](auto& out, const auto& v, double)
                                              {
                                                  out = v[0];
                                              });
        EXPECT_THROW(second(u), std::runtime_error);
    }

    TEST(point_schemes, adaptive_advection_stays_close_to_the_uniform_one)
    {
        // With s = 2 the details are O(h^4): the scheme, applied on each
        // point's level with dt proportional to h, needs order 3.
        using Mesh = PointMesh<PointMeshConfig<1, 2, 2>>;
        const Box<double, 1> box({0.}, {1.});
        const std::array<double, 1> a{1.};
        const auto exact = [](const auto& x, double t)
        {
            const double r = x[0] - t - 0.3;
            return std::exp(-r * r / 0.002);
        };
        constexpr std::size_t max_level = 9;
        const double dt                 = 0.5 / (1 << max_level);
        constexpr std::size_t n_steps   = 200;
        const auto conv                 = make_upwind<3>(a);

        Mesh uniform(box, max_level, max_level);
        const auto reference = reconstruct_dense(evolve(uniform, conv, 1., dt, n_steps, 0., exact, true), max_level);

        for (double eps : {1e-3, 1e-4})
        {
            Mesh mesh(box, 4, max_level);
            const auto adaptive = reconstruct_dense(evolve(mesh, conv, 1., dt, n_steps, eps, exact, true), max_level);
            double error        = 0;
            for (std::size_t k = 0; k < reference.size(); ++k)
            {
                error = std::max(error, std::abs(adaptive[k] - reference[k]));
            }
            // Harten's bound: each step adds at most O(epsilon)
            EXPECT_LT(error, static_cast<double>(n_steps) * eps) << "eps " << eps;
            EXPECT_LT(mesh.nb_cells(id_t::cells), reference.size() / 2) << "eps " << eps;
        }
    }

    TEST(point_schemes, adaptive_diffusion_stays_close_to_the_uniform_one)
    {
        using Mesh = PointMesh<PointMeshConfig<1, 2, 1>>;
        const Box<double, 1> box({0.}, {1.});
        constexpr double nu = 0.01;
        constexpr double t0 = 0.05;
        const auto exact    = [](const auto& x, double t)
        {
            const double r = x[0] - 0.4;
            return std::sqrt(t0 / (t + t0)) * std::exp(-r * r / (4. * nu * (t + t0)));
        };
        constexpr std::size_t max_level = 9;
        const double h                  = 1. / (1 << max_level);
        const double dt                 = 0.4 * h * h / nu;
        constexpr std::size_t n_steps   = 200;
        const auto lap                  = make_laplacian<1>();

        Mesh uniform(box, max_level, max_level);
        const auto reference = reconstruct_dense(evolve(uniform, lap, -nu, dt, n_steps, 0., exact), max_level);

        for (double eps : {1e-3, 1e-4})
        {
            Mesh mesh(box, 4, max_level);
            const auto adaptive = reconstruct_dense(evolve(mesh, lap, -nu, dt, n_steps, eps, exact), max_level);
            double error        = 0;
            for (std::size_t k = 0; k < reference.size(); ++k)
            {
                error = std::max(error, std::abs(adaptive[k] - reference[k]));
            }
            EXPECT_LT(error, static_cast<double>(n_steps) * eps) << "eps " << eps;
            EXPECT_LT(mesh.nb_cells(id_t::cells), reference.size() / 2) << "eps " << eps;
        }
    }

    TEST(point_schemes, advection_along_the_diagonal_keeps_the_mesh_symmetric)
    {
        // With a = (1, 1) and a Gaussian centred on the diagonal, the exact
        // solution is symmetric under the exchange of x and y; the upwind
        // schemes and the adaptation preserve it exactly, step after step.
        const std::array<double, 2> a{1., 1.};
        const auto exact = [](const auto& x, double t)
        {
            const double X = x[0] - t - 0.3;
            const double Y = x[1] - t - 0.3;
            return std::exp(-(X * X + Y * Y) / 0.005);
        };
        constexpr std::size_t max_level = 6;
        const double dt                 = 0.25 / (1 << max_level);
        const auto transposed_defects   = [](const auto& mesh)
        {
            std::size_t defects = 0;
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                const auto& real = mesh[id_t::cells][level];
                for_each_cell(real,
                              [&](const auto& cell)
                              {
                                  const xt::xtensor_fixed<int, xt::xshape<2>> image{cell.indices[1], cell.indices[0]};
                                  defects += find(real, image) == -1 ? 1 : 0;
                              });
            }
            return defects;
        };

        PointMesh<PointMeshConfig<2, 2, 1>> mesh1(unit_2d, 3, max_level);
        evolve(mesh1, make_upwind(a), 1., dt, 60, 1e-3, exact);
        EXPECT_GT(mesh1.nb_cells(max_level, id_t::cells), 0u);
        EXPECT_EQ(transposed_defects(mesh1), 0u);

        PointMesh<PointMeshConfig<2, 2, 2>> mesh3(unit_2d, 3, max_level);
        evolve(mesh3, make_upwind<3>(a), 1., dt, 60, 1e-3, exact, true);
        EXPECT_GT(mesh3.nb_cells(max_level, id_t::cells), 0u);
        EXPECT_EQ(transposed_defects(mesh3), 0u);
    }
}
