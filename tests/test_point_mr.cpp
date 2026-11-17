// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <cmath>

#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/cell_array.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/field.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>

namespace samurai::fd
{
    namespace
    {
        using id_t = PointMeshId;

        double cubic(double x)
        {
            return 1. - 2. * x + 3. * x * x - 4. * x * x * x;
        }

        double quintic(double x)
        {
            return cubic(x) + 5. * std::pow(x, 4) - 6. * std::pow(x, 5);
        }

        // Sets the real points with f, fills the other points from them,
        // and checks every stored point against f.
        template <class Mesh, class Func>
        void expect_reproduced(Mesh& mesh, Func&& f)
        {
            auto u = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = f(cell.corner());
                          });
            update_ghosts(u);
            for_each_cell(mesh[id_t::reference],
                          [&](const auto& cell)
                          {
                              EXPECT_NEAR(u[cell], f(cell.corner()), 1e-12) << "level " << cell.level << " at " << cell.corner();
                          });
        }

        // level 4 resolves [0, 1/2], level 3 the rest of [0, 1]
        CellArray<1> half_refined_1d()
        {
            CellList<1> real;
            real[4][{}].add_interval({0, 9});
            real[3][{}].add_interval({5, 9});
            return {real};
        }
    }

    TEST(point_mr, injection_and_prediction_reproduce_a_cubic_1d)
    {
        PointMesh<PointMeshConfig<1, 4, 1>> mesh(Box<double, 1>({0.}, {1.}), 2, 4, half_refined_1d());
        ASSERT_FALSE(mesh[id_t::predicted][4].empty());
        expect_reproduced(mesh,
                          [](const auto& x)
                          {
                              return cubic(x[0]);
                          });
    }

    TEST(point_mr, order_6_reproduces_a_quintic_1d)
    {
        PointMesh<PointMeshConfig<1, 6, 1>> mesh(Box<double, 1>({0.}, {1.}), 3, 4, half_refined_1d());
        expect_reproduced(mesh,
                          [](const auto& x)
                          {
                              return quintic(x[0]);
                          });
    }

    TEST(point_mr, injection_and_prediction_reproduce_a_bicubic_2d)
    {
        // level 3 resolves x <= 1/2, level 2 the rest of [0, 1]^2
        CellList<2> real;
        for (int j = 0; j <= 8; ++j)
        {
            real[3][{j}].add_interval({0, 5});
        }
        for (int j = 0; j <= 4; ++j)
        {
            real[2][{j}].add_interval({3, 5});
        }
        PointMesh<PointMeshConfig<2, 4, 1>> mesh(Box<double, 2>({0., 0.}, {1., 1.}), 2, 3, CellArray<2>(real));
        ASSERT_FALSE(mesh[id_t::predicted][3].empty());

        expect_reproduced(mesh,
                          [](const auto& x)
                          {
                              return cubic(x[0]) * cubic(x[1]) + x[0] * x[0] * x[1];
                          });
    }

    TEST(point_mr, details_vanish_on_polynomials_and_not_beyond)
    {
        PointMesh<PointMeshConfig<1, 4, 1>> mesh(Box<double, 1>({0.}, {1.}), 2, 4);
        auto u = make_scalar_field<double>("u", mesh);

        const auto check = [&](auto&& f, bool expect_zero)
        {
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = f(cell.corner(0));
                          });
            update_ghosts(u);
            double max_detail = 0;
            for (int i = 1; i < 16; i += 2)
            {
                max_detail = std::max(max_detail, std::abs(point_detail(u, 4, point_coords_t<decltype(mesh)>{i})));
            }
            if (expect_zero)
            {
                EXPECT_LT(max_detail, 1e-12);
            }
            else
            {
                EXPECT_GT(max_detail, 1e-6);
            }
        };

        check(cubic, true);
        check(
            [](double x)
            {
                return std::pow(x, 4);
            },
            false);
    }
}
