// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <memory>
#include <numbers>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/arguments.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "test_common.hpp"

// With several MPI processes, adapt_to_initial_condition refuses the blocks and the meshes of the
// comparisons are distributed: tests/mpi/test_mr_initial_condition.cpp covers that case.
#ifdef SAMURAI_WITH_MPI
#define SKIP_WITH_SEVERAL_PROCESSES()                                 \
    if (boost::mpi::communicator{}.size() > 1)                        \
    {                                                                 \
        GTEST_SKIP() << "compares the cells of one MPI process only"; \
    }
#else
#define SKIP_WITH_SEVERAL_PROCESSES()
#endif

namespace samurai
{
    namespace
    {
        constexpr std::size_t min_level = 2;

        // The max level of the comparisons, so that the uniform mesh at the max level stays small.
        template <std::size_t dim>
        constexpr std::size_t max_level = dim == 1 ? 12 : (dim == 2 ? 7 : 5);

        template <std::size_t dim>
        double sq_dist(const auto& x, const std::array<double, 3>& c)
        {
            double r2 = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                r2 += (x[d] - c[d]) * (x[d] - c[d]);
            }
            return r2;
        }

        // The initial conditions of the comparisons: smooth, steep, and structures that the centres of
        // the coarse cells do not see.
        template <std::size_t dim>
        auto initial_conditions()
        {
            using point_t = xt::xtensor_fixed<double, xt::xshape<dim>>;
            using f_t     = double (*)(const point_t&);
            return std::vector<std::pair<const char*, f_t>>{
                {"bump",
                 [](const point_t& x)
                 {
                     return std::exp(-50. * sq_dist<dim>(x, {0.4, 0.4, 0.45}));
                 }},
                {"front",
                 [](const point_t& x)
                 {
                     return std::tanh((std::sqrt(sq_dist<dim>(x, {0.4, 0.45, 0.5})) - 0.25) / 0.01);
                 }},
                // As thin as a cell of the max level: it holds the centre of one of them.
                {"thin slab",
                 [](const point_t& x)
                 {
                     return std::abs(x[0] - 0.5003) < 0.5 / (1 << max_level<dim>) ? 1. : 0.;
                 }},
                // A whole number of periods per cell of the coarse levels.
                {"aliased sine",
                 [](const point_t& x)
                 {
                     return std::sin(2. * std::numbers::pi * 8. * x[0] + 0.3);
                 }},
                // Across the corner of the domain, seen through the periodic boundaries when there are.
                {"corner bump",
                 [](const point_t& x)
                 {
                     double r2 = 0.;
                     for (std::size_t d = 0; d < dim; ++d)
                     {
                         double dx = x[d] - 0.03;
                         dx -= std::round(dx);
                         r2 += dx * dx;
                     }
                     return std::exp(-200. * r2);
                 }},
                // Across the boundary of a block of level 1.
                {"step on the block boundary",
                 [](const point_t& x)
                 {
                     return x[dim - 1] < 0.5 ? 0. : 1.;
                 }},
            };
        }

        template <std::size_t dim>
        auto make_config(bool periodic, std::size_t start_level)
        {
            return mesh_config<dim>().min_level(min_level).max_level(max_level<dim>).start_level(start_level).periodic(periodic).disable_args_parse();
        }

        template <std::size_t dim, class Config>
        auto unit_box_mesh(const Config& config)
        {
            return mra::make_mesh(Box<double, dim>{xt::zeros<double>({dim}), xt::ones<double>({dim})}, config);
        }

        // The cells and the values of an adapted field, comparable with operator==.
        template <class Field>
        auto cells_and_values(const Field& u)
        {
            using mesh_id_t = typename Field::mesh_t::mesh_id_t;
            std::vector<double> values;
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              if constexpr (Field::is_scalar)
                              {
                                  values.push_back(u[cell]);
                              }
                              else
                              {
                                  for (std::size_t c = 0; c < Field::n_comp; ++c)
                                  {
                                      values.push_back(u[cell][c]);
                                  }
                              }
                          });
            return std::make_pair(u.mesh()[mesh_id_t::cells], values);
        }

        // The adaptation to `f` of a scalar field on the unit box.
        template <std::size_t dim, class Function>
        auto adapt(const Function& f, bool periodic, std::size_t start_level, const initial_condition_blocks& blocks, double eps = 1e-3)
        {
            auto mesh = unit_box_mesh<dim>(make_config<dim>(periodic, start_level));
            auto u    = make_scalar_field<double>("u", mesh);
            if (!periodic)
            {
                make_bc<Neumann<1>>(u, 0.);
            }
            auto mra_config = samurai::mra_config().epsilon(eps);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        }

        constexpr initial_condition_blocks uniform{.level = 0};

        // Sets args::refine_boundary for its lifetime.
        class refine_boundary_guard
        {
          public:

            explicit refine_boundary_guard(bool value)
            {
                args::refine_boundary = value;
            }

            ~refine_boundary_guard()
            {
                args::refine_boundary = m_saved;
            }

            refine_boundary_guard(const refine_boundary_guard&)            = delete;
            refine_boundary_guard& operator=(const refine_boundary_guard&) = delete;
            refine_boundary_guard(refine_boundary_guard&&)                 = delete;
            refine_boundary_guard& operator=(refine_boundary_guard&&)      = delete;

          private:

            bool m_saved = args::refine_boundary;
        };

        // The default prediction, counting its calls.
        struct counting_prediction
        {
            int calls = 0;

            auto operator()(auto& new_field, const auto& old_field)
            {
                ++calls;
                return prediction<1, true>(new_field, old_field);
            }
        };

        // Same, but move-only: it cannot be copied into the adaptation of a block.
        struct move_only_prediction
        {
            std::unique_ptr<int> move_only;
            int* calls;

            auto operator()(auto& new_field, const auto& old_field)
            {
                ++*calls;
                return prediction<1, true>(new_field, old_field);
            }
        };
    }

    template <typename T>
    class adapt_initial_condition_test : public ::testing::Test
    {
    };

    using adapt_initial_condition_types = ::testing::
        Types<std::integral_constant<std::size_t, 1>, std::integral_constant<std::size_t, 2>, std::integral_constant<std::size_t, 3>>;

    TYPED_TEST_SUITE(adapt_initial_condition_test, adapt_initial_condition_types, );

    // A multiresolution mesh built at its start level holds all its cells at that level.
    TYPED_TEST(adapt_initial_condition_test, mr_mesh_at_start_level)
    {
        static constexpr std::size_t dim = TypeParam::value;

        auto mesh       = unit_box_mesh<dim>(make_config<dim>(false, 3));
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        EXPECT_EQ(test::global_sum(mesh[mesh_id_t::cells][3].nb_cells()), std::size_t(1) << (3 * dim));
        EXPECT_EQ(test::global_sum(mesh.nb_cells(mesh_id_t::cells)), std::size_t(1) << (3 * dim));
    }

    // The domain of a mesh built from a box is flagged as a box at the max level, where domain() reads it,
    // whatever the start level, and the adaptation keeps the flag. Without it, samurai takes the domain for
    // one with a hole: same results, but much slower mesh constructions with MPI.
    TYPED_TEST(adapt_initial_condition_test, domain_of_a_box_is_a_box_at_any_start_level)
    {
        static constexpr std::size_t dim = TypeParam::value;

        for (std::size_t start_level : {min_level, max_level<dim>})
        {
            auto mesh = unit_box_mesh<dim>(make_config<dim>(false, start_level));
            EXPECT_TRUE(mesh.domain().is_box()) << "start level " << start_level;

            auto u = make_scalar_field<double>("u", mesh);
            make_bc<Neumann<1>>(u, 0.);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            auto f          = [](const auto& x)
            {
                return std::tanh((x[0] - 0.4) / 0.05);
            };
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f);
            EXPECT_TRUE(mesh.domain().is_box()) << "after the adaptation, start level " << start_level;
        }
    }

    // Whatever the block layout and the start level, the result is that of the uniform mesh at the max
    // level, cells and values bit for bit, periodic or not.
    TYPED_TEST(adapt_initial_condition_test, blocks_give_the_result_of_the_uniform_mesh)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = TypeParam::value;
        constexpr std::size_t L          = max_level<dim>;

        // The halo is made of cells of level level + depth - 2: when the domain has 2^4 of them or less per
        // direction, a block near a boundary holds the whole domain with its halo, which is slow and close
        // to comparing the uniform mesh with itself. In 3D, a small max level leaves smaller blocks on the
        // periodic domain only; blocks_give_the_result_of_the_uniform_mesh_with_a_boundary_3d has the other.
        auto layouts = [](bool periodic)
        {
            std::vector<initial_condition_blocks> res{{}};
            if constexpr (dim < 3)
            {
                res.push_back({.level = 2, .depth = 5, .halo = 1});
                res.push_back({.level = L - 5, .depth = 5, .halo = 2});
            }
            else if (periodic)
            {
                res.push_back({.level = 1, .depth = 4});
            }
            return res;
        };
        for (bool periodic : {false, true})
        {
            for (const auto& [name, f] : initial_conditions<dim>())
            {
                const auto reference = adapt<dim>(f, periodic, L, uniform);
                EXPECT_TRUE(adapt<dim>(f, periodic, min_level, {}) == reference) << name << ", periodic " << periodic << ", start level";
                for (const auto& blocks : layouts(periodic))
                {
                    const auto result = adapt<dim>(f, periodic, L, blocks);
                    EXPECT_TRUE(result.first == reference.first) << name << ", periodic " << periodic << ", blocks " << blocks.level << " "
                                                                 << blocks.depth << " " << blocks.halo << ": the cells differ";
                    EXPECT_TRUE(result.second == reference.second) << name << ", periodic " << periodic << ", blocks " << blocks.level
                                                                   << " " << blocks.depth << " " << blocks.halo << ": the values differ";
                }
            }
        }
    }

    // A cell of the max level holds the value of the initial condition at its centre, or its cell average
    // with a quadrature; a coarser cell holds the field projection of the values of its descendants of
    // the max level, summed in the order of detail::project_cell. No value is computed on a coarse cell.
    TYPED_TEST(adapt_initial_condition_test, values_are_projections_of_the_max_level_values)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = TypeParam::value;
        if constexpr (dim < 3)
        {
            constexpr std::size_t L = max_level<dim>;
            const auto f            = initial_conditions<dim>()[1].second;
            const GaussLegendre<7> quadrature;

            auto check = [&](bool average)
            {
                auto mesh       = unit_box_mesh<dim>(make_config<dim>(false, min_level));
                auto u          = make_scalar_field<double>("u", mesh);
                auto mra_config = samurai::mra_config().epsilon(1e-3);
                if (average)
                {
                    make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, quadrature);
                }
                else
                {
                    make_MRAdapt(u).adapt_to_initial_condition(mra_config, f);
                }

                using cell_t         = typename decltype(mesh)::cell_t;
                using indices_t      = typename cell_t::indices_t;
                const auto origin    = mesh.origin_point();
                const double scaling = mesh.scaling_factor();

                auto value = [&](auto&& self, std::size_t level, const indices_t& indices) -> double
                {
                    if (level == L)
                    {
                        const cell_t cell(origin, scaling, level, indices, 0);
                        return average ? quadrature.template average<1>(cell, f) : f(cell.center());
                    }
                    auto child = [&](int di, int dj)
                    {
                        indices_t c = 2 * indices;
                        c[0] += di;
                        if constexpr (dim == 2)
                        {
                            c[1] += dj;
                        }
                        return self(self, level + 1, c);
                    };
                    double sum = 0;
                    sum += child(0, 0) + child(1, 0);
                    if constexpr (dim == 2)
                    {
                        sum += child(0, 1) + child(1, 1);
                    }
                    return sum * (1. / static_cast<double>(std::size_t{1} << dim));
                };

                bool coarse_cells = false;
                bool exact        = true;
                for_each_cell(mesh,
                              [&](const auto& cell)
                              {
                                  coarse_cells = coarse_cells || cell.level < L;
                                  exact        = exact && u[cell] == value(value, cell.level, cell.indices);
                              });
                EXPECT_TRUE(coarse_cells);
                EXPECT_TRUE(exact) << (average ? "cell averages" : "centre values");
            };
            check(false);
            check(true);
        }
    }

    // A vector field.
    TEST(adapt_initial_condition, vector_field)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        auto run                         = [](const initial_condition_blocks& blocks)
        {
            auto mesh = unit_box_mesh<dim>(make_config<dim>(true, min_level));
            auto u    = make_vector_field<double, 2>("u", mesh);
            auto f    = [](const auto& x)
            {
                return xt::xtensor_fixed<double, xt::xshape<2>>{std::exp(-50. * sq_dist<dim>(x, {0.4, 0.4, 0.})), x[0] < 0.3 ? 1. : 0.};
            };
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };
        const auto reference = run(uniform);
        EXPECT_TRUE(run({}) == reference);
        EXPECT_TRUE(run({.level = 2, .depth = 5, .halo = 1}) == reference);
    }

    // The adaptation to a front near the boundary of the unit square, with a square hole or not.
    auto adapt_with_a_boundary(bool hole, int stencil_radius, const initial_condition_blocks& blocks, double eps, auto make_condition)
    {
        static constexpr std::size_t dim = 2;
        DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        if (hole)
        {
            domain.remove({0.25, 0.25}, {0.75, 0.75});
        }
        auto config = mesh_config<dim>().min_level(4).max_level(8).scaling_factor(1.).max_stencil_radius(stencil_radius).disable_args_parse();
        auto mesh = mra::make_mesh(domain, config);
        auto u    = make_scalar_field<double>("u", mesh);
        make_condition(u);
        auto f = [](const auto& x)
        {
            return std::tanh((x[0] - 0.23) / 0.01);
        };
        auto mra_config = samurai::mra_config().epsilon(eps);
        make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
        return cells_and_values(u);
    }

    // On a domain with a boundary, the blocks near it take a halo of 2 ghost_width + 1 cells: the result
    // is still that of the uniform mesh, whatever the boundary conditions and their stencil radius. The
    // smallest halo is half the ghost width, rounded up: 2 cells for a stencil radius of 3 or 4, where a
    // halo of 1 cell is refused.
    TEST(adapt_initial_condition, blocks_give_the_result_of_the_uniform_mesh_with_a_boundary)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "DomainBuilder is not implemented with MPI";
#endif
        auto check = [](int stencil_radius, auto make_condition)
        {
            const auto smallest_halo = static_cast<std::size_t>(std::max(stencil_radius, 2) + 1) / 2;
            for (bool hole : {false, true})
            {
                if (smallest_halo > 1)
                {
                    EXPECT_THROW(adapt_with_a_boundary(hole, stencil_radius, {.level = 2, .depth = 6, .halo = 1}, 1e-1, make_condition),
                                 std::invalid_argument);
                }
                for (double eps : {1e-1, 1e-3})
                {
                    const auto reference = adapt_with_a_boundary(hole, stencil_radius, uniform, eps, make_condition);
                    for (const initial_condition_blocks blocks : {
                             initial_condition_blocks{},
                             initial_condition_blocks{.level = 2, .depth = 6, .halo = smallest_halo},
                             initial_condition_blocks{.level = 3, .depth = 5, .halo = smallest_halo}
                    })
                    {
                        EXPECT_TRUE(adapt_with_a_boundary(hole, stencil_radius, blocks, eps, make_condition) == reference)
                            << "hole " << hole << ", stencil radius " << stencil_radius << ", eps " << eps << ", blocks " << blocks.level
                            << " " << blocks.depth << " " << blocks.halo;
                    }
                }
            }
        };
        check(1,
              [](auto& u)
              {
                  make_bc<Neumann<1>>(u, 0.);
              });
        check(1,
              [](auto& u)
              {
                  make_bc<Dirichlet<1>>(u, 1.);
              });
        check(2,
              [](auto& u)
              {
                  make_bc<Dirichlet<2>>(u, 1.);
              });
        check(3,
              [](auto& u)
              {
                  make_bc<Dirichlet<3>>(u, 1.);
              });
        check(4,
              [](auto& u)
              {
                  make_bc<Dirichlet<4>>(u, 1.);
              });
    }

    // Same in 3D, on the unit cube, with a max level that leaves blocks smaller than the domain.
    TEST(adapt_initial_condition, blocks_give_the_result_of_the_uniform_mesh_with_a_boundary_3d)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 3;
        auto run                         = [](const initial_condition_blocks& blocks)
        {
            auto config     = mesh_config<dim>().min_level(min_level).max_level(6).disable_args_parse();
            auto mesh       = unit_box_mesh<dim>(config);
            auto u          = make_scalar_field<double>("u", mesh);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_bc<Neumann<1>>(u, 0.);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, initial_conditions<dim>()[1].second, blocks);
            return cells_and_values(u);
        };
        EXPECT_TRUE(run({.level = 1, .depth = 5}) == run(uniform));
    }

    // A random state for which coarsening a level until it stopped changing took 12 passes: a decision
    // travelled along the side of the hole further than the halo, and the blocks gave another mesh than
    // the uniform one. With one pass per level, they give the same.
    TEST(adapt_initial_condition, decisions_do_not_travel_along_a_boundary)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        auto noise                       = [](std::uint64_t h)
        {
            h ^= h >> 31;
            h *= 0x9E3779B97F4A7C15ULL;
            h ^= h >> 29;
            h *= 0xBF58476D1CE4E5B9ULL;
            h ^= h >> 32;
            return static_cast<double>(h >> 11) / 9007199254740992. - .5;
        };
        auto f = [&](const auto& x)
        {
            std::uint64_t h = 12545831869472016724ULL;
            for (std::size_t d = 0; d < dim; ++d)
            {
                h = h * 1000003U + static_cast<std::uint64_t>(std::floor(x[d] * 64)) + 17;
            }
            return 2. * x[1] + 0.21325372292252304 * (3.998476541972172e-05 * noise(h))
                 + (std::abs(x[0] - 0.41887619248217484) < 0.0014175283271610276 ? 1. : 0.);
        };
        auto run = [&](const initial_condition_blocks& blocks)
        {
            DomainBuilder<dim> domain({0., 0.}, {1., 1.});
            domain.remove({0.25, 0.5}, {0.75, 1.});
            auto config = mesh_config<dim>().min_level(4).max_level(8).scaling_factor(1.).max_stencil_radius(4).disable_args_parse();
            auto mesh   = mra::make_mesh(domain, config);
            auto u      = make_scalar_field<double>("u", mesh);
            make_bc<Dirichlet<1>>(u, 1.);
            auto mra_config = samurai::mra_config().epsilon(0.00026683736917544983).regularity(1);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };
        const auto reference = run(uniform);
        EXPECT_TRUE(run({}) == reference);
        EXPECT_TRUE(run({.level = 1, .depth = 7}) == reference);
        EXPECT_TRUE(run({.level = 2, .depth = 6}) == reference);
    }

    // The halo holds the graduation: half its width, rounded up. The automatic one follows it, a
    // smaller one is refused.
    TEST(adapt_initial_condition, halo_of_a_wide_graduation)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        for (std::size_t width : {3, 4})
        {
            auto run = [&](const initial_condition_blocks& blocks)
            {
                auto config     = mesh_config<dim>().min_level(2).max_level(8).graduation_width(width).periodic(true).disable_args_parse();
                auto mesh       = unit_box_mesh<dim>(config);
                auto u          = make_scalar_field<double>("u", mesh);
                auto mra_config = samurai::mra_config().epsilon(1e-3);
                make_MRAdapt(u).adapt_to_initial_condition(mra_config, initial_conditions<dim>()[1].second, blocks);
                return cells_and_values(u);
            };
            const auto reference = run(uniform);
            EXPECT_TRUE(run({}) == reference);
            EXPECT_TRUE(run({.level = 2, .depth = 4, .halo = 2}) == reference);
            EXPECT_THROW(run({.level = 2, .depth = 4, .halo = 1}), std::invalid_argument);
        }
    }

    // Periodic in some direction, a domain with a hole gets no boundary condition on the sides of the
    // hole in the periodic directions, which the mesh of a block, not periodic, would apply: the
    // automatic layout computes the uniform mesh, and a layout set by the caller is refused.
    // DomainBuilder is not periodic: the domain is the cells of level 4 of the unit square but a square
    // hole.
    TEST(adapt_initial_condition, no_block_on_a_periodic_domain_with_a_hole)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        auto run                         = [](const initial_condition_blocks& blocks)
        {
            CellList<dim> cells;
            for (int j = 0; j < 16; ++j)
            {
                if (j >= 4 && j < 12)
                {
                    cells[4][{j}].add_interval({0, 4});
                    cells[4][{j}].add_interval({12, 16});
                }
                else
                {
                    cells[4][{j}].add_interval({0, 16});
                }
            }
            auto mesh = mra::make_mesh(cells, mesh_config<dim>().min_level(4).max_level(7).periodic(true).disable_args_parse());
            auto u    = make_scalar_field<double>("u", mesh);
            make_bc<Neumann<1>>(u, 0.);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            const auto f    = initial_conditions<dim>()[1].second;
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };
        EXPECT_TRUE(run({}) == run(uniform));
        try
        {
            run({.level = 3, .depth = 2});
            ADD_FAILURE() << "blocks accepted on a periodic domain with a hole";
        }
        catch (const std::invalid_argument& e)
        {
            EXPECT_NE(std::string(e.what()).find("with a hole"), std::string::npos) << e.what();
        }
    }

    // With --refine-boundary, the automatic layout keeps the boundary at the max level as the uniform
    // mesh does.
    TEST(adapt_initial_condition, refine_boundary)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        const refine_boundary_guard guard(true);
        const auto f         = initial_conditions<dim>()[0].second;
        const auto reference = adapt<dim>(f, false, min_level, uniform);
        EXPECT_TRUE(adapt<dim>(f, false, min_level, {}) == reference);
    }

    // The blocks call the prediction function of the adaptation, not a copy: one passed as an lvalue is
    // the caller's object, and a move-only one is accepted.
    TEST(adapt_initial_condition, prediction_function_is_shared_with_the_blocks)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        constexpr initial_condition_blocks blocks{.level = 2, .depth = 5, .halo = 1};
        const auto f         = initial_conditions<dim>()[1].second;
        const auto reference = adapt<dim>(f, true, min_level, blocks);
        auto run             = [&](auto&& prediction_fn)
        {
            auto mesh       = unit_box_mesh<dim>(make_config<dim>(true, min_level));
            auto u          = make_scalar_field<double>("u", mesh);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(std::forward<decltype(prediction_fn)>(prediction_fn), u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };

        // The move-only function is moved in once and counts every call; the lvalue sees as many calls
        // only if no block works on a copy of it.
        int move_only_calls = 0;
        EXPECT_TRUE(run(move_only_prediction{std::make_unique<int>(), &move_only_calls}) == reference);
        EXPECT_GT(move_only_calls, 0);

        counting_prediction counting;
        EXPECT_TRUE(run(counting) == reference);
        EXPECT_EQ(counting.calls, move_only_calls);
    }

    TEST(adapt_initial_condition, rejects_relative_details_and_invalid_blocks)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 1;
        auto mesh                        = unit_box_mesh<dim>(make_config<dim>(true, min_level));
        auto u                           = make_scalar_field<double>("u", mesh);
        auto adaptation                  = make_MRAdapt(u);
        const auto f                     = initial_conditions<dim>()[0].second;

        auto relative = samurai::mra_config().relative_detail(true);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(relative, f), std::invalid_argument);

        auto mra_config = samurai::mra_config();
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 2, .depth = 1}), std::invalid_argument);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 2, .depth = 2, .halo = 0}), std::invalid_argument);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 8, .depth = 5}), std::invalid_argument);
        EXPECT_THROW(adaptation.adapt_to_initial_condition(mra_config, f, {.level = 1, .depth = 2}), std::invalid_argument);
    }

    // The halo must hold the smallest halo that the call computes, the prediction stencil radius and
    // half the ghost width: a smaller one is rejected before any computation.
    TEST(adapt_initial_condition, rejects_a_halo_smaller_than_the_prediction_stencil)
    {
        EXPECT_THROW(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 1}, 2, 12, 2, ""), std::invalid_argument);
        EXPECT_TRUE(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 2}, 2, 12, 2, "").has_value());
        EXPECT_TRUE(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 1}, 2, 12, 1, "").has_value());
    }

    // When blocks cannot be used, the automatic layout gives no block and a layout set by the caller is
    // refused.
    TEST(adapt_initial_condition, resolves_no_block_when_blocks_cannot_be_used)
    {
        constexpr const char* refusal = "with several MPI processes yet";
        EXPECT_FALSE(detail::resolve_initial_condition_blocks({}, 2, 12, 1, refusal).has_value());
        EXPECT_FALSE(detail::resolve_initial_condition_blocks({.halo = 6}, 2, 12, 1, refusal).has_value());
        EXPECT_FALSE(detail::resolve_initial_condition_blocks({.level = 0}, 2, 12, 1, refusal).has_value());
        EXPECT_THROW(detail::resolve_initial_condition_blocks({.level = 2, .depth = 3, .halo = 6}, 2, 12, 1, refusal), std::invalid_argument);
        EXPECT_THROW(detail::resolve_initial_condition_blocks({.depth = 3}, 2, 12, 1, refusal), std::invalid_argument);
    }

    // Sets args::min_level and args::start_level, as --min-level and --start-level do, for its lifetime.
    class level_arguments_guard
    {
      public:

        level_arguments_guard(std::size_t min_level_arg, std::size_t start_level_arg)
        {
            args::min_level   = min_level_arg;
            args::start_level = start_level_arg;
        }

        ~level_arguments_guard()
        {
            args::min_level   = m_min_level;
            args::start_level = m_start_level;
        }

        level_arguments_guard(const level_arguments_guard&)            = delete;
        level_arguments_guard& operator=(const level_arguments_guard&) = delete;
        level_arguments_guard(level_arguments_guard&&)                 = delete;
        level_arguments_guard& operator=(level_arguments_guard&&)      = delete;

      private:

        std::size_t m_min_level   = args::min_level;
        std::size_t m_start_level = args::start_level;
    };

    // With --min-level and --start-level on the command line, the mesh of the call reads them, the
    // meshes of the blocks keep their own levels: the result is still that of the uniform mesh.
    TEST(adapt_initial_condition, command_line_levels)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        static constexpr std::size_t dim = 2;
        const level_arguments_guard guard(min_level, min_level);
        const auto f = initial_conditions<dim>()[1].second;
        auto run     = [&](const initial_condition_blocks& blocks)
        {
            auto config = mesh_config<dim>().min_level(min_level + 1).max_level(max_level<dim>).periodic(true);
            auto mesh   = unit_box_mesh<dim>(config);
            EXPECT_EQ(mesh.min_level(), min_level);
            auto u          = make_scalar_field<double>("u", mesh);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            return cells_and_values(u);
        };
        const auto reference = run(uniform);
        EXPECT_TRUE(run({.level = 3, .depth = 3, .halo = 1}) == reference);
        EXPECT_TRUE(run({.level = 2, .depth = 5, .halo = 1}) == reference);
    }

    // With equal min and max levels, the mesh is uniform and holds the values at the centres.
    TEST(adapt_initial_condition, single_level)
    {
        SKIP_WITH_SEVERAL_PROCESSES();
        auto mesh       = unit_box_mesh<1>(mesh_config<1>().min_level(4).max_level(4).disable_args_parse());
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        auto u          = make_scalar_field<double>("u", mesh);
        auto mra_config = samurai::mra_config();
        auto f          = [](const auto& x)
        {
            return std::exp(-50. * sq_dist<1>(x, {0.4, 0., 0.}));
        };
        make_MRAdapt(u).adapt_to_initial_condition(mra_config, f);
        EXPECT_EQ(mesh.nb_cells(mesh_id_t::cells), 16);
        for_each_cell(mesh,
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(u[cell], f(cell.center()));
                      });
    }
}
