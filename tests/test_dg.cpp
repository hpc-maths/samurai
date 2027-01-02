// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <array>
#include <cmath>
#include <numbers>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/dg.hpp>

namespace samurai
{
    namespace
    {
        template <std::size_t dim>
        using Point = std::array<double, dim>;

        template <std::size_t dim>
        struct Advection
        {
            Point<dim> velocity;

            Point<dim> flux(const Point<dim>&, double u) const
            {
                Point<dim> f;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    f[d] = velocity[d] * u;
                }
                return f;
            }

            Point<dim> speed(const Point<dim>&, double) const
            {
                Point<dim> s;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    s[d] = std::abs(velocity[d]);
                }
                return s;
            }
        };

        template <std::size_t dim>
        struct Burgers
        {
            Point<dim> flux(const Point<dim>&, double u) const
            {
                Point<dim> f;
                f.fill(0.5 * u * u);
                return f;
            }

            Point<dim> speed(const Point<dim>&, double u) const
            {
                Point<dim> s;
                s.fill(std::abs(u));
                return s;
            }
        };

        // [0, 1]^dim with cells of level 2, and of level 3 where x < 1/4 or x >= 3/4 and, in 2D, where y >= 1/2 too:
        // level jumps in every direction and both senses, through the periodic boundaries included.
        template <std::size_t dim>
        auto two_level_mesh(bool periodic)
        {
            auto config  = mesh_config<dim, 0>().min_level(2).max_level(3).periodic(periodic).max_stencil_radius(1).disable_args_parse();
            using mesh_t = MRMesh<decltype(config)>;
            typename mesh_t::cl_type cells;
            const auto add_block = [&](int i, auto... j)
            {
                const bool fine = (i == 0 || i == 3) && ((j >= 2) && ...);
                if constexpr (dim == 1)
                {
                    fine ? cells[3][{}].add_interval({2 * i, 2 * i + 2}) : cells[2][{}].add_point(i);
                }
                else
                {
                    const int row = std::get<0>(std::tuple{j...});
                    if (fine)
                    {
                        cells[3][{2 * row}].add_interval({2 * i, 2 * i + 2});
                        cells[3][{2 * row + 1}].add_interval({2 * i, 2 * i + 2});
                    }
                    else
                    {
                        cells[2][{row}].add_point(i);
                    }
                }
            };
            for (int i = 0; i < 4; ++i)
            {
                if constexpr (dim == 1)
                {
                    add_block(i);
                }
                else
                {
                    for (int j = 0; j < 4; ++j)
                    {
                        add_block(i, j);
                    }
                }
            }
            return mra::make_mesh(cells, config);
        }

        // a polynomial of degree `degree` in each direction, and its derivative along d
        template <std::size_t degree, std::size_t dim>
        double polynomial(const Point<dim>& x, std::size_t derivative = dim)
        {
            double product = 1.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                double value = 0.;
                for (std::size_t k = 0; k <= degree; ++k)
                {
                    const double c = 1. + 0.5 * static_cast<double>(k) - static_cast<double>(d);
                    if (d != derivative)
                    {
                        value += c * std::pow(x[d], k);
                    }
                    else if (k > 0)
                    {
                        value += c * static_cast<double>(k) * std::pow(x[d], k - 1);
                    }
                }
                product *= value;
            }
            return product;
        }

        template <std::size_t dim_, std::size_t degree_>
        struct Space
        {
            static constexpr std::size_t dim    = dim_;
            static constexpr std::size_t degree = degree_;
        };
    }

    template <class T>
    struct dg_space : public ::testing::Test
    {
    };

    using dg_spaces = ::testing::Types<Space<1, 0>, Space<1, 1>, Space<1, 2>, Space<1, 3>, Space<2, 0>, Space<2, 1>, Space<2, 2>>;
    TYPED_TEST_SUITE(dg_space, dg_spaces, );

    TYPED_TEST(dg_space, prolongation_then_projection_is_the_identity)
    {
        constexpr std::size_t dim    = TypeParam::dim;
        constexpr std::size_t degree = TypeParam::degree;
        constexpr std::size_t n      = dg::n_modes<dim, degree>;

        std::array<double, n> parent;
        for (std::size_t m = 0; m < n; ++m)
        {
            parent[m] = 1. + std::sin(static_cast<double>(m));
        }
        std::array<double, n> projected{};
        for (std::size_t c = 0; c < (std::size_t{1} << dim); ++c)
        {
            std::array<std::size_t, dim> child;
            Point<dim> in_parent;
            Point<dim> in_child;
            for (std::size_t d = 0; d < dim; ++d)
            {
                child[d]     = (c >> d) & 1;
                in_child[d]  = 0.3 + 0.2 * static_cast<double>(d);
                in_parent[d] = 0.5 * (in_child[d] + static_cast<double>(child[d]));
            }
            std::array<double, n> on_child;
            dg::prolongate<degree>(child, parent.data(), on_child.data());
            EXPECT_NEAR(dg::evaluate<degree>(on_child.data(), in_child), dg::evaluate<degree>(parent.data(), in_parent), 1e-13);

            std::array<double, n> part;
            dg::restrict_from_child<degree>(child, on_child.data(), part.data());
            for (std::size_t m = 0; m < n; ++m)
            {
                projected[m] += part[m];
            }
        }
        for (std::size_t m = 0; m < n; ++m)
        {
            EXPECT_NEAR(projected[m], parent[m], 1e-13);
        }
    }

    TYPED_TEST(dg_space, ghosts_reproduce_polynomials)
    {
        constexpr std::size_t dim    = TypeParam::dim;
        constexpr std::size_t degree = TypeParam::degree;
        constexpr std::size_t n      = dg::n_modes<dim, degree>;

        auto mesh       = two_level_mesh<dim>(false);
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        auto u          = dg::make_field<degree>("u", mesh);
        u.fill(std::nan(""));
        const auto f = [](const Point<dim>& x)
        {
            return polynomial<degree>(x);
        };
        dg::project<degree>(u, f);
        dg::update_ghosts<degree>(u);

        std::size_t n_ghosts = 0;
        for (std::size_t level = 1; level <= 3; ++level)
        {
            auto ghosts = difference(intersection(mesh[mesh_id_t::reference][level], self(mesh.domain()).on(level)),
                                     mesh[mesh_id_t::cells][level]);
            for_each_cell(mesh,
                          ghosts,
                          [&](const auto& cell)
                          {
                              ++n_ghosts;
                              Point<dim> xi;
                              Point<dim> x;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  xi[d] = 0.2 + 0.5 * static_cast<double>(d);
                                  x[d]  = cell.corner(d) + cell.length * xi[d];
                              }
                              const double* coefficients = u.data() + static_cast<std::size_t>(cell.index) * n;
                              EXPECT_NEAR(dg::evaluate<degree>(coefficients, xi), degree == 0 ? 1. - (dim - 1) * 1. : f(x), 1e-12)
                                  << "level " << level;
                          });
        }
        EXPECT_GT(n_ghosts, 0u);
    }

    // For u in Q_p over the whole domain, the traces agree at every face and L(u) = -a . grad u exactly:
    // wrong traces, fluxes or test functions at a level jump or at a boundary would show.
    TYPED_TEST(dg_space, operator_is_exact_on_polynomials_across_level_jumps)
    {
        constexpr std::size_t dim    = TypeParam::dim;
        constexpr std::size_t degree = TypeParam::degree;
        constexpr std::size_t n      = dg::n_modes<dim, degree>;

        for (const double sign : {1., -1.})
        {
            Advection<dim> law;
            for (std::size_t d = 0; d < dim; ++d)
            {
                law.velocity[d] = sign * (1. - 1.7 * static_cast<double>(d));
            }
            const auto f = [](const Point<dim>& x)
            {
                return polynomial<degree>(x);
            };
            auto op = dg::make_dg_operator<degree, dim>(law);
            op.exterior_value(
                [&](const Point<dim>& x, double)
                {
                    return f(x);
                });

            auto mesh     = two_level_mesh<dim>(false);
            auto u        = dg::make_field<degree>("u", mesh);
            auto residual = dg::make_field<degree>("residual", mesh);
            auto expected = dg::make_field<degree>("expected", mesh);
            dg::project<degree>(u, f);
            dg::project<degree>(expected,
                                [&](const Point<dim>& x)
                                {
                                    double sum = 0.;
                                    for (std::size_t d = 0; d < dim; ++d)
                                    {
                                        sum -= law.velocity[d] * polynomial<degree>(x, d);
                                    }
                                    return sum;
                                });
            op(residual, u);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              for (std::size_t m = 0; m < n; ++m)
                              {
                                  const auto k = static_cast<std::size_t>(cell.index) * n + m;
                                  EXPECT_NEAR(residual.data()[k], expected.data()[k], 1e-11);
                              }
                          });
        }
    }

    TYPED_TEST(dg_space, operator_is_conservative_across_level_jumps)
    {
        constexpr std::size_t dim    = TypeParam::dim;
        constexpr std::size_t degree = TypeParam::degree;

        auto mesh     = two_level_mesh<dim>(true);
        auto u        = dg::make_field<degree>("u", mesh);
        auto residual = dg::make_field<degree>("residual", mesh);
        dg::project<degree>(u,
                            [](const Point<dim>& x)
                            {
                                double value = 0.3;
                                for (const double c : x)
                                {
                                    value += std::sin(5. * c);
                                }
                                return value;
                            });
        dg::make_dg_operator<degree, dim>(Burgers<dim>{})(residual, u);
        double largest = 0.;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          largest = std::max(largest, std::abs(residual.data()[static_cast<std::size_t>(cell.index) * residual.n_comp]));
                      });
        EXPECT_GT(largest, 1e-1);
        EXPECT_NEAR(dg::integral(residual), 0., 1e-13);
    }

    TEST(dg, operator_needs_an_exterior_value_outside_a_boundary)
    {
        auto mesh     = two_level_mesh<1>(false);
        auto u        = dg::make_field<1>("u", mesh);
        auto residual = dg::make_field<1>("residual", mesh);
        u.fill(1.);
        EXPECT_THROW((dg::make_dg_operator<1, 1>(Burgers<1>{})(residual, u)), std::invalid_argument);
    }

    // For p = 0 the detail is half the difference of the two children: Haar, and Harten's multiresolution.
    TEST(dg, detail_of_degree_0_is_the_half_difference_of_the_children)
    {
        auto config = mesh_config<1, 0>().min_level(0).max_level(3).periodic(true).max_stencil_radius(1).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, 1>({0.}, {1.}), config);
        auto u      = dg::make_field<0>("u", mesh);
        const std::array<double, 8> values{4., 6., 5., 5., 1., 1., 2., 0.};
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          u.data()[cell.index] = values[static_cast<std::size_t>(cell.indices[0])];
                      });
        dg::update_ghosts<0>(u);
        std::vector<double> details;
        dg::for_each_detail<0>(u,
                               2,
                               Interval<int>{0, 4},
                               xt::xtensor_fixed<int, xt::xshape<0>>{},
                               [&](std::size_t, double value)
                               {
                                   details.push_back(value);
                               });
        ASSERT_EQ(details.size(), 4u);
        EXPECT_NEAR(details[0], 1., 1e-14);
        EXPECT_NEAR(details[1], 0., 1e-14);
        EXPECT_NEAR(details[2], 0., 1e-14);
        EXPECT_NEAR(details[3], 1., 1e-14);
    }

    TYPED_TEST(dg_space, details_decay_with_the_order_of_the_space)
    {
        constexpr std::size_t dim    = TypeParam::dim;
        constexpr std::size_t degree = TypeParam::degree;

        const auto largest_detail = [](std::size_t level)
        {
            auto config = mesh_config<dim, 0>().min_level(1).max_level(level + 1).periodic(true).max_stencil_radius(1).disable_args_parse();
            typename Box<double, dim>::point_t lower;
            typename Box<double, dim>::point_t upper;
            lower.fill(0.);
            upper.fill(1.);
            auto mesh       = mra::make_mesh(Box<double, dim>(lower, upper), config);
            using mesh_id_t = typename decltype(mesh)::mesh_id_t;
            auto u          = dg::make_field<degree>("u", mesh);
            dg::project<degree>(u,
                                [](const Point<dim>& x)
                                {
                                    double value = 1.;
                                    for (const double c : x)
                                    {
                                        value *= std::sin(2. * std::numbers::pi * c);
                                    }
                                    return value;
                                });
            dg::update_ghosts<degree>(u);
            double max = 0.;
            self(mesh[mesh_id_t::cells][level + 1])
                .on(level)(
                    [&](const auto& i, const auto& index)
                    {
                        dg::for_each_detail<degree>(u,
                                                    level,
                                                    i,
                                                    index,
                                                    [&](std::size_t, double value)
                                                    {
                                                        max = std::max(max, value);
                                                    });
                    });
            return max;
        };
        const double rate = std::log2(largest_detail(4) / largest_detail(5));
        EXPECT_NEAR(rate, static_cast<double>(degree + 1), 0.1);
    }

    TEST(dg, limiter_keeps_the_means_and_the_linear_functions)
    {
        auto config = mesh_config<2, 0>().min_level(4).max_level(4).periodic(true).max_stencil_radius(1).disable_args_parse();
        auto mesh   = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), config);
        auto u      = dg::make_field<2>("u", mesh);
        // linear on each half, with a jump through x = 1/2 and the periodic boundaries
        dg::project<2>(
            u,
            [](const Point<2>& x)
            {
                return x[0] + (x[0] > 0.53 ? 5. : 0.);
            },
            16);
        auto limited = dg::make_field<2>("limited", mesh);
        limited      = u;
        dg::limit<2>(limited);

        constexpr std::size_t n = dg::n_modes<2, 2>;
        bool changed            = false;
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          const auto k = static_cast<std::size_t>(cell.index) * n;
                          EXPECT_DOUBLE_EQ(limited.data()[k], u.data()[k]);
                          const bool away = cell.indices[0] > 0 && cell.indices[0] < 7;
                          for (std::size_t m = 1; m < n; ++m)
                          {
                              changed = changed || std::abs(limited.data()[k + m] - u.data()[k + m]) > 1e-3;
                              if (away)
                              {
                                  EXPECT_NEAR(limited.data()[k + m], u.data()[k + m], 1e-13);
                              }
                          }
                      });
        EXPECT_TRUE(changed);
    }

    // The adaptive scheme stays within epsilon of the uniform one, conserves the mass and uses fewer cells.
    TYPED_TEST(dg_space, adaptive_scheme_stays_close_to_the_uniform_one)
    {
        constexpr std::size_t dim       = TypeParam::dim;
        constexpr std::size_t degree    = TypeParam::degree;
        constexpr std::size_t max_level = dim == 1 ? 8 : 6;
        if constexpr (degree > 0)
        {
            const auto initial = [](const Point<dim>& x)
            {
                double r2 = 0.;
                for (const double c : x)
                {
                    r2 += (c - 0.4) * (c - 0.4);
                }
                return std::exp(-100. * r2);
            };
            const auto solve = [&](auto& mesh, double epsilon)
            {
                auto u        = dg::make_field<degree>("u", mesh);
                auto stage    = dg::make_field<degree>("stage", mesh);
                auto residual = dg::make_field<degree>("residual", mesh);
                dg::project<degree>(u, initial);
                auto adapt = dg::make_adapt<degree>(u, stage, residual);
                Advection<dim> law;
                law.velocity.fill(1.);
                const auto op     = dg::make_dg_operator<degree, dim>(law);
                const double mass = dg::integral(u);
                adapt.initialize(epsilon);
                const double dt = 0.5 * std::pow(0.5, max_level) / ((2. * degree + 1.) * dim);
                for (std::size_t it = 0; it < 60; ++it)
                {
                    adapt(epsilon, 1);
                    dg::ssp_rk_step<degree>(u, stage, residual, op, dt, [](auto&) {});
                }
                EXPECT_NEAR(dg::integral(u), mass, 1e-13);
                return u;
            };
            typename Box<double, dim>::point_t lower;
            typename Box<double, dim>::point_t upper;
            lower.fill(0.);
            upper.fill(1.);
            const Box<double, dim> box(lower, upper);
            auto config = mesh_config<dim, 0>().min_level(max_level).max_level(max_level).periodic(true).max_stencil_radius(1).disable_args_parse();
            auto uniform_mesh    = mra::make_mesh(box, config);
            const auto reference = solve(uniform_mesh, 0.);
            for (const double epsilon : {1e-2, 1e-4})
            {
                auto mesh       = mra::make_mesh(box, config.min_level(2));
                const auto u    = solve(mesh, epsilon);
                using mesh_id_t = typename decltype(mesh)::mesh_id_t;
                EXPECT_LT(dg::l1_distance<degree>(u, reference), epsilon);
                EXPECT_LT(mesh.nb_cells(mesh_id_t::cells), uniform_mesh.nb_cells(mesh_id_t::cells));
            }
        }
    }
}
