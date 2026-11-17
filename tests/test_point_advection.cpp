// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>

#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/field.hpp>
#include <samurai/schemes/fd/advection.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>

namespace samurai::fd
{
    namespace
    {
        using id_t = PointMeshId;

        // Advects u0 with the upwind scheme, adapting the mesh at every step
        // when epsilon > 0, and returns the final field.
        template <class Mesh, class U0>
        auto advect(Mesh& mesh, const std::array<double, Mesh::dim>& a, double dt, std::size_t n_steps, double epsilon, U0&& u0)
        {
            const auto exact = [&](double t)
            {
                return [&, t](const auto& x)
                {
                    auto y = x;
                    for (std::size_t d = 0; d < Mesh::dim; ++d)
                    {
                        y[d] -= a[d] * t;
                    }
                    return u0(y);
                };
            };

            auto u    = make_scalar_field<double>("u", mesh);
            auto unp1 = make_scalar_field<double>("unp1", mesh);
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = u0(cell.corner());
                          });

            double t = 0;
            for (std::size_t n = 0; n < n_steps; ++n)
            {
                if (epsilon > 0)
                {
                    adapt(mesh, u, epsilon);
                }
                impose_inflow(u, a, exact(t));
                update_ghosts(u);

                unp1.resize();
                upwind_advection_step(u, unp1, a, dt);
                t += dt;
                impose_inflow(unp1, a, exact(t));
                std::swap(u.array(), unp1.array());
            }
            update_ghosts(u);
            return u;
        }
    }

    TEST(point_advection, inflow_boundary_follows_the_velocity)
    {
        using Mesh = PointMesh<PointMeshConfig<2, 4, 1>>;
        const Mesh mesh(Box<double, 2>({0., 0.}, {1., 1.}), 2, 2);

        // a = (1, -0.5): inflow on x = 0 and y = 1
        std::size_t n_inflow = 0;
        for_each_inflow_point(mesh,
                              {1., -0.5},
                              [&](std::size_t, const auto&, const auto& x)
                              {
                                  ++n_inflow;
                                  EXPECT_TRUE(x[0] == 0. || x[1] == 1.);
                              });
        EXPECT_EQ(n_inflow, 5u + 5u - 1u);
    }

    TEST(point_advection, an_affine_profile_is_advected_exactly_on_an_adaptive_mesh)
    {
        // level 3 resolves x <= 1/2, level 2 the rest: the scheme runs on both
        // levels and reads predicted ghosts at the interface.
        CellList<2> real;
        for (int j = 0; j <= 8; ++j)
        {
            real[3][{j}].add_interval({0, 5});
        }
        for (int j = 0; j <= 4; ++j)
        {
            real[2][{j}].add_interval({3, 5});
        }
        using Mesh = PointMesh<PointMeshConfig<2, 4, 1>>;
        Mesh mesh(Box<double, 2>({0., 0.}, {1., 1.}), 2, 3, CellArray<2>(real));
        ASSERT_FALSE(mesh[id_t::predicted][3].empty());

        const std::array<double, 2> a{1., 0.5};
        const auto u0 = [](const auto& x)
        {
            return 1. + 2. * x[0] - 3. * x[1];
        };
        const double dt     = 0.02;
        const std::size_t n = 10;
        const auto u        = advect(mesh, a, dt, n, 0., u0);

        const double t = dt * static_cast<double>(n);
        for_each_cell(mesh[id_t::reference],
                      [&](const auto& cell)
                      {
                          const double expected = 1. + 2. * (cell.corner(0) - a[0] * t) - 3. * (cell.corner(1) - a[1] * t);
                          EXPECT_NEAR(u[cell], expected, 1e-12) << "level " << cell.level << " at " << cell.corner();
                      });
    }

    TEST(point_advection, adaptive_solution_stays_close_to_the_uniform_one)
    {
        using Mesh = PointMesh<PointMeshConfig<1, 4, 1>>;
        const Box<double, 1> box({0.}, {1.});
        const std::array<double, 1> a{1.};
        const auto u0 = [](const auto& x)
        {
            return std::exp(-(x[0] - 0.3) * (x[0] - 0.3) / 0.002);
        };
        constexpr std::size_t max_level = 9;
        const double dt                 = 0.5 / (1 << max_level);
        constexpr std::size_t n_steps   = 200;

        Mesh uniform(box, max_level, max_level);
        const auto reference = reconstruct_dense(advect(uniform, a, dt, n_steps, 0., u0), max_level);

        for (double eps : {1e-3, 1e-4})
        {
            Mesh mesh(box, 4, max_level);
            const auto adaptive = reconstruct_dense(advect(mesh, a, dt, n_steps, eps, u0), max_level);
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
}
