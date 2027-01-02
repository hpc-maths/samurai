// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/arguments.hpp>
#include <samurai/mr/config.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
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

        double front(double x)
        {
            return std::tanh((x - 0.3) / 0.01);
        }

        template <class Mesh, class Func>
        void set_real_points(Mesh& mesh, ScalarField<Mesh, double>& u, Func&& f)
        {
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = f(cell.corner());
                          });
        }

        // max over the points of max_level of |reconstruction - f|
        template <class Mesh, class Func>
        double reconstruction_error(const ScalarField<Mesh, double>& u, Func&& f)
        {
            const auto& mesh  = u.mesh();
            const auto values = reconstruct_dense(u, mesh.max_level());
            const Mesh uniform(mesh.box(), mesh.max_level(), mesh.max_level());
            double error  = 0;
            std::size_t k = 0;
            // for_each_cell walks x fastest, like the dense storage
            for_each_cell(uniform[id_t::cells],
                          [&](const auto& cell)
                          {
                              error = std::max(error, std::abs(values[k++] - f(cell.corner())));
                          });
            EXPECT_EQ(k, values.size());
            return error;
        }

        template <class Mesh>
        std::vector<std::size_t> real_points_per_level(const Mesh& mesh)
        {
            std::vector<std::size_t> n;
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                n.push_back(mesh.nb_cells(level, id_t::cells));
            }
            return n;
        }

        using Mesh1d = PointMesh<PointMeshConfig<1, 2, 1>>;
        const Box<double, 1> unit_1d({0.}, {1.});
    }

    TEST(point_adapt, a_cubic_coarsens_to_the_coarsest_level)
    {
        Mesh1d mesh(unit_1d, 2, 6);
        auto u       = make_scalar_field<double>("u", mesh);
        const auto f = [](const auto& x)
        {
            return cubic(x[0]);
        };
        set_real_points(mesh, u, f);

        fd::adapt(mesh, u, 1e-6);

        EXPECT_EQ(mesh.nb_cells(id_t::cells), mesh.domain(2).nb_cells());
        EXPECT_EQ(mesh.nb_cells(2, id_t::cells), 5u);
        EXPECT_LT(reconstruction_error(u, f), 1e-12);
    }

    TEST(point_adapt, a_front_is_refined_locally_within_epsilon)
    {
        constexpr double eps = 1e-3;
        Mesh1d mesh(unit_1d, 3, 10);
        auto u       = make_scalar_field<double>("u", mesh);
        const auto f = [](const auto& x)
        {
            return front(x[0]);
        };
        set_real_points(mesh, u, f);

        fd::adapt(mesh, u, eps);

        // the finest level in use holds the front and nothing far from it
        std::size_t finest = mesh.max_level();
        while (finest > mesh.min_level() && mesh[id_t::cells][finest].empty())
        {
            --finest;
        }
        EXPECT_GE(finest, 8u);
        for_each_cell(mesh[id_t::cells][finest],
                      [&](const auto& cell)
                      {
                          EXPECT_LT(std::abs(cell.corner(0) - 0.3), 0.05);
                      });
        EXPECT_LT(mesh.nb_cells(id_t::cells), 1025u / 4);

        const double error = reconstruction_error(u, f);
        EXPECT_LT(error, 2 * eps) << "error " << error;
    }

    TEST(point_adapt, adaptation_is_stable)
    {
        Mesh1d mesh(unit_1d, 3, 9);
        auto u = make_scalar_field<double>("u", mesh);
        set_real_points(mesh,
                        u,
                        [](const auto& x)
                        {
                            return front(x[0]);
                        });

        fd::adapt(mesh, u, 1e-3);
        const auto first = real_points_per_level(mesh);
        fd::adapt(mesh, u, 1e-3);
        EXPECT_EQ(real_points_per_level(mesh), first);
    }

    TEST(point_adapt, error_decreases_with_epsilon)
    {
        const auto f = [](const auto& x)
        {
            return front(x[0]);
        };
        std::vector<double> errors;
        for (double eps : {1e-2, 1e-3, 1e-4})
        {
            Mesh1d mesh(unit_1d, 3, 10);
            auto u = make_scalar_field<double>("u", mesh);
            set_real_points(mesh, u, f);
            fd::adapt(mesh, u, eps);
            errors.push_back(reconstruction_error(u, f));
            EXPECT_LT(errors.back(), 2 * eps) << "eps " << eps;
        }
        EXPECT_LT(errors[2], errors[0]);
    }

    TEST(point_adapt, a_2d_gaussian_is_refined_within_epsilon)
    {
        using Mesh2d         = PointMesh<PointMeshConfig<2, 2, 1>>;
        constexpr double eps = 1e-3;
        Mesh2d mesh(Box<double, 2>({0., 0.}, {1., 1.}), 2, 7);
        auto u       = make_scalar_field<double>("u", mesh);
        const auto f = [](const auto& x)
        {
            const double r2 = (x[0] - 0.4) * (x[0] - 0.4) + (x[1] - 0.6) * (x[1] - 0.6);
            return std::exp(-r2 / 0.005);
        };
        set_real_points(mesh, u, f);

        fd::adapt(mesh, u, eps);

        EXPECT_LT(mesh.nb_cells(id_t::cells), 129u * 129u / 4);
        const double error = reconstruction_error(u, f);
        EXPECT_LT(error, 2 * eps) << "error " << error;
    }

    namespace
    {
        // number of real points whose image by `map` (applied to the
        // coordinates at their level) is not a real point of the same level
        template <class Mesh, class Map>
        std::size_t symmetry_defects(const Mesh& mesh, Map&& map)
        {
            std::size_t defects = 0;
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                const auto& real = mesh[id_t::cells][level];
                const auto n     = static_cast<int>(mesh.last_index(level, 0));
                for_each_cell(real,
                              [&](const auto& cell)
                              {
                                  const auto image = map(cell.indices, n);
                                  defects += find(real, image) == -1 ? 1 : 0;
                              });
            }
            return defects;
        }

        using Mesh2d = PointMesh<PointMeshConfig<2, 2, 1>>;
        using xy_t   = xt::xtensor_fixed<int, xt::xshape<2>>;
    }

    TEST(point_adapt, adaptation_keeps_the_symmetries_of_the_data)
    {
        // a Gaussian centred on the domain centre is invariant under both
        // reflections and the exchange of x and y: so must be the mesh
        Mesh2d mesh(Box<double, 2>({0., 0.}, {1., 1.}), 3, 7);
        auto u = make_scalar_field<double>("u", mesh);
        set_real_points(mesh,
                        u,
                        [](const auto& x)
                        {
                            return std::exp(-((x[0] - 0.5) * (x[0] - 0.5) + (x[1] - 0.5) * (x[1] - 0.5)) / 0.005);
                        });
        auto MRadaptation = make_MRAdapt(u);
        auto mra_config   = samurai::mra_config().epsilon(1e-3);
        MRadaptation(mra_config);
        ASSERT_GT(mesh.nb_cells(7, id_t::cells), 0u);

        EXPECT_EQ(symmetry_defects(mesh,
                                   [](const auto& p, int n)
                                   {
                                       return xy_t{n - p[0], p[1]};
                                   }),
                  0u);
        EXPECT_EQ(symmetry_defects(mesh,
                                   [](const auto& p, int n)
                                   {
                                       return xy_t{p[0], n - p[1]};
                                   }),
                  0u);
        EXPECT_EQ(symmetry_defects(mesh,
                                   [](const auto& p, int)
                                   {
                                       return xy_t{p[1], p[0]};
                                   }),
                  0u);
    }
}
