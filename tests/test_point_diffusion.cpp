// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <cmath>

#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/field.hpp>
#include <samurai/schemes/fd/diffusion.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>

namespace samurai::fd
{
    namespace
    {
        using id_t = PointMeshId;

        // Runs the heat equation from u(., 0), with the exact solution on the
        // boundary, adapting the mesh at every step when epsilon > 0.
        template <class Mesh, class Exact>
        auto diffuse(Mesh& mesh, double nu, double dt, std::size_t n_steps, double epsilon, Exact&& exact)
        {
            auto u    = make_scalar_field<double>("u", mesh);
            auto unp1 = make_scalar_field<double>("unp1", mesh);
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = exact(cell.corner(), 0.);
                          });

            double t = 0;
            for (std::size_t n = 0; n < n_steps; ++n)
            {
                if (epsilon > 0)
                {
                    adapt(mesh, u, epsilon);
                }
                impose_boundary(u,
                                [&](const auto& x)
                                {
                                    return exact(x, t);
                                });
                update_ghosts(u);

                unp1.resize();
                diffusion_step(u, unp1, nu, dt);
                t += dt;
                impose_boundary(unp1,
                                [&](const auto& x)
                                {
                                    return exact(x, t);
                                });
                std::swap(u.array(), unp1.array());
            }
            update_ghosts(u);
            return u;
        }
    }

    TEST(point_diffusion, a_quadratic_is_diffused_exactly_on_an_adaptive_mesh)
    {
        // level 3 resolves x <= 1/2, level 2 the rest: the coarse points read
        // their finest-spacing neighbours from the reconstruction.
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

        constexpr double nu = 0.1;
        // u = x^2 + y^2 + 4 nu t solves the heat equation, and both the
        // centred Laplacian and explicit Euler are exact on it.
        const auto exact = [](const auto& x, double t)
        {
            return x[0] * x[0] + x[1] * x[1] + 4. * nu * t;
        };
        const double dt      = 0.01;
        const std::size_t n  = 10;
        const auto u         = diffuse(mesh, nu, dt, n, 0., exact);
        const double t_final = dt * static_cast<double>(n);
        for_each_cell(mesh[id_t::reference],
                      [&](const auto& cell)
                      {
                          EXPECT_NEAR(u[cell], exact(cell.corner(), t_final), 1e-12) << "level " << cell.level << " at " << cell.corner();
                      });
    }

    TEST(point_diffusion, adaptive_solution_stays_close_to_the_uniform_one)
    {
        using Mesh = PointMesh<PointMeshConfig<1, 4, 1>>;
        const Box<double, 1> box({0.}, {1.});
        constexpr double nu = 0.01;
        constexpr double t0 = 0.05; // initial width sqrt(4 nu t0) ~ 0.045
        const auto exact    = [](const auto& x, double t)
        {
            const double r = x[0] - 0.4;
            return std::sqrt(t0 / (t + t0)) * std::exp(-r * r / (4. * nu * (t + t0)));
        };
        constexpr std::size_t max_level = 9;
        const double h                  = 1. / (1 << max_level);
        const double dt                 = 0.4 * h * h / nu;
        constexpr std::size_t n_steps   = 200;

        Mesh uniform(box, max_level, max_level);
        const auto reference = reconstruct_dense(diffuse(uniform, nu, dt, n_steps, 0., exact), max_level);

        for (double eps : {1e-3, 1e-4})
        {
            Mesh mesh(box, 4, max_level);
            const auto adaptive = reconstruct_dense(diffuse(mesh, nu, dt, n_steps, eps, exact), max_level);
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
