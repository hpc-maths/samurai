// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Recursive coordinate bisection, in 1D, 2D and 3D: shape and balance of the parts, for any number of parts,
// independence from the starting decomposition, holes, periodic directions, empty ranks, weights, and the
// migration invariants.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/field.hpp>
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/strategies/rcb.hpp>
#include <samurai/load_balancing/weight.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace lb  = samurai::load_balancing;
namespace mpi = boost::mpi;

namespace
{
    template <class DimConstant>
    class LoadBalancingRCB : public samurai_test::MpiTest
    {
      public:

        static constexpr std::size_t dim = DimConstant::value;
        using Mesh                       = samurai::MRMesh<samurai::mesh_config<dim>>;
        using mesh_id_t                  = typename Mesh::mesh_id_t;
        using box_t                      = samurai::Box<double, dim>;
        using point_t                    = lb::RCBPoint<dim>;
        using corner_t                   = std::array<std::int64_t, dim>;

        // The corner of a point and its part, gathered on every rank in the order of the corners.
        using parts_t = std::vector<std::pair<corner_t, int>>;

        static constexpr std::size_t level = dim == 3 ? 4 : 5;

        static box_t cube(double low, double high)
        {
            xt::xtensor_fixed<double, xt::xshape<dim>> min_corner;
            xt::xtensor_fixed<double, xt::xshape<dim>> max_corner;
            min_corner.fill(low);
            max_corner.fill(high);
            return {min_corner, max_corner};
        }

        static auto config(std::size_t min_level, std::size_t max_level)
        {
            return samurai::mesh_config<dim>().min_level(min_level).max_level(max_level);
        }

        static Mesh corner_refined_mesh()
        {
            return samurai_test::make_locally_refined_mesh<Mesh>(cube(0., 1.),
                                                                 level,
                                                                 [](const auto& cell)
                                                                 {
                                                                     bool in_corner = true;
                                                                     for (std::size_t d = 0; d < dim; ++d)
                                                                     {
                                                                         in_corner = in_corner && cell.center(d) < 0.5;
                                                                     }
                                                                     return in_corner;
                                                                 });
        }

        static auto analytic_field(Mesh& mesh)
        {
            auto u = samurai::make_scalar_field<double>("u", mesh);
            samurai::for_each_cell(mesh[mesh_id_t::cells],
                                   [&](const auto& cell)
                                   {
                                       u[cell] = samurai_test::analytic(cell);
                                   });
            return u;
        }

        static std::size_t global_sum(std::size_t n)
        {
            return mpi::all_reduce(mpi::communicator{}, n, std::plus<std::size_t>());
        }

        /// Balances `mesh`, checks that no cell and no value is lost, and returns the statistics.
        template <class Weight>
        static auto balance(Mesh& mesh, const Weight& weight)
        {
            auto u                  = analytic_field(mesh);
            const auto cells_before = mesh[mesh_id_t::cells];
            const auto count_before = global_sum(mesh.nb_cells(mesh_id_t::cells));
            const auto stats        = lb::make_load_balancer<lb::RCB>().load_balance_with_stats(weight, u);
            samurai_test::check_lb_invariants(mesh,
                                              cells_before,
                                              count_before,
                                              [&](const auto& cell)
                                              {
                                                  return u[cell] == samurai_test::analytic(cell);
                                              });
            return stats;
        }

        /// The cells of this rank are the same as those of `other`.
        static void expect_same_subdomain(const Mesh& mesh, const Mesh& other)
        {
            EXPECT_TRUE_ALL_RANKS(samurai_test::same_cell_set(mesh[mesh_id_t::cells], other[mesh_id_t::cells]));
        }

        static parts_t gather_parts(const parts_t& local)
        {
            std::vector<std::int64_t> flat;
            for (const auto& [corner, part] : local)
            {
                flat.insert(flat.end(), corner.begin(), corner.end());
                flat.push_back(part);
            }
            std::vector<std::vector<std::int64_t>> all;
            mpi::all_gather(mpi::communicator{}, flat, all);
            parts_t parts;
            for (const auto& values : all)
            {
                for (std::size_t i = 0; i < values.size(); i += dim + 1)
                {
                    corner_t corner;
                    std::copy_n(values.begin() + static_cast<std::ptrdiff_t>(i), dim, corner.begin());
                    parts.emplace_back(corner, static_cast<int>(values[i + dim]));
                }
            }
            std::sort(parts.begin(), parts.end());
            return parts;
        }

        /// Cuts a uniform grid of `n` points per direction into `n_parts`. Rank `owner(k)` holds the point number
        /// `k`, of weight `weight(k)`.
        template <class Owner, class Weight>
        static parts_t cut_grid(std::int64_t n, int n_parts, Owner&& owner, Weight&& weight)
        {
            mpi::communicator world;
            std::vector<point_t> points;
            std::int64_t n_points = 1;
            for (std::size_t d = 0; d < dim; ++d)
            {
                n_points *= n;
            }
            for (std::int64_t k = 0; k < n_points; ++k)
            {
                if (owner(k) == world.rank())
                {
                    point_t point{{}, weight(k), static_cast<std::size_t>(k)};
                    auto rest = k;
                    for (auto& x : point.corner)
                    {
                        x = rest % n;
                        rest /= n;
                    }
                    points.push_back(point);
                }
            }
            parts_t local;
            lb::rcb_partition(points,
                              n_parts,
                              world,
                              [&](const auto& point, int part)
                              {
                                  local.emplace_back(point.corner, part);
                              });
            return gather_parts(local);
        }
    };

    template <std::size_t dim>
    using Dim  = std::integral_constant<std::size_t, dim>;
    using Dims = ::testing::Types<Dim<1>, Dim<2>, Dim<3>>;
    TYPED_TEST_SUITE(LoadBalancingRCB, Dims, );

    // Many more parts than ranks, a power of two or not: every point gets one part, the bounding boxes of the
    // parts do not overlap, and each depth of the recursion adds at most half the weight of a plane to the error.
    TYPED_TEST(LoadBalancingRCB, parts_are_balanced_boxes)
    {
        constexpr std::size_t dim = TestFixture::dim;
        mpi::communicator world;
        const std::int64_t n = dim == 1 ? 512 : (dim == 2 ? 48 : 16);
        for (const int n_parts : {1, 2, 3, 5, 7, 16, 37})
        {
            const auto parts = TestFixture::cut_grid(
                n,
                n_parts,
                [&](std::int64_t k)
                {
                    return static_cast<int>(k % world.size());
                },
                [](std::int64_t)
                {
                    return 1.;
                });
            const auto n_points = static_cast<std::size_t>(std::llround(std::pow(n, dim)));
            ASSERT_EQ(parts.size(), n_points);

            std::vector<double> load(static_cast<std::size_t>(n_parts), 0.);
            typename TestFixture::corner_t low;
            typename TestFixture::corner_t high;
            low.fill(std::numeric_limits<std::int64_t>::max());
            high.fill(std::numeric_limits<std::int64_t>::lowest());
            std::vector<std::pair<decltype(low), decltype(high)>> boxes(load.size(), {low, high});
            for (const auto& [corner, part] : parts)
            {
                ASSERT_TRUE(part >= 0 && part < n_parts);
                const auto p = static_cast<std::size_t>(part);
                load[p] += 1.;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    boxes[p].first[d]  = std::min(boxes[p].first[d], corner[d]);
                    boxes[p].second[d] = std::max(boxes[p].second[d], corner[d]);
                }
            }
            const double mean  = static_cast<double>(n_points) / n_parts;
            const double plane = std::pow(n, dim - 1);
            const double bound = 0.5 * plane * std::ceil(std::log2(n_parts));
            for (std::size_t p = 0; p < load.size(); ++p)
            {
                EXPECT_GT(load[p], 0.);
                EXPECT_LE(std::abs(load[p] - mean), bound) << "part " << p << " of " << n_parts;
                for (std::size_t q = 0; q < p; ++q)
                {
                    bool apart = false;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        apart = apart || boxes[p].second[d] < boxes[q].first[d] || boxes[q].second[d] < boxes[p].first[d];
                    }
                    EXPECT_TRUE(apart) << "parts " << p << " and " << q << " of " << n_parts;
                }
            }
        }
    }

    // The same points held by other ranks get the same parts, also when a single rank holds them all.
    TYPED_TEST(LoadBalancingRCB, parts_do_not_depend_on_the_owners)
    {
        mpi::communicator world;
        const auto weight = [](std::int64_t k)
        {
            return static_cast<double>(1 + (k * 7919) % 13);
        };
        const auto spread = TestFixture::cut_grid(
            16,
            11,
            [&](std::int64_t k)
            {
                return static_cast<int>(k % world.size());
            },
            weight);
        const auto concentrated = TestFixture::cut_grid(
            16,
            11,
            [&](std::int64_t)
            {
                return world.size() - 1;
            },
            weight);
        EXPECT_TRUE_ALL_RANKS(spread == concentrated);
    }

    TYPED_TEST(LoadBalancingRCB, uniform_mesh)
    {
        auto mesh        = samurai::mra::make_mesh(TestFixture::cube(0., 1.), TestFixture::config(TestFixture::level, TestFixture::level));
        const auto stats = TestFixture::balance(mesh, lb::weight::uniform());
        EXPECT_TRUE_ALL_RANKS(stats.imbalance_after <= 0.05);
        EXPECT_TRUE_ALL_RANKS(mesh.nb_cells(TestFixture::mesh_id_t::cells) > 0);
    }

    // Two levels, and a weight that depends on the level: the weighted load is balanced, not the number of cells.
    // A second call moves nothing.
    TYPED_TEST(LoadBalancingRCB, weighted_mesh_then_nothing_moves)
    {
        auto mesh         = TestFixture::corner_refined_mesh();
        const auto weight = lb::weight::per_level(
            [](std::size_t l)
            {
                return l > TestFixture::level ? 4. : 1.;
            });
        const auto stats = TestFixture::balance(mesh, weight);
        EXPECT_TRUE_ALL_RANKS(stats.imbalance_after <= 0.12);
        const auto again = TestFixture::balance(mesh, weight);
        EXPECT_TRUE_ALL_RANKS(again.cells_migrated_out == 0);
    }

    // Coordinates of both signs.
    TYPED_TEST(LoadBalancingRCB, negative_indices)
    {
        auto mesh        = samurai::mra::make_mesh(TestFixture::cube(-1., 1.), TestFixture::config(TestFixture::level, TestFixture::level));
        auto u           = samurai::make_scalar_field<double>("u", mesh, 1.);
        const auto count = TestFixture::global_sum(mesh.nb_cells(TestFixture::mesh_id_t::cells));
        const auto stats = lb::make_load_balancer<lb::RCB>().load_balance_with_stats(lb::weight::uniform(), u);
        EXPECT_TRUE_ALL_RANKS(stats.imbalance_after <= 0.05);
        EXPECT_TRUE_ALL_RANKS(TestFixture::global_sum(mesh.nb_cells(TestFixture::mesh_id_t::cells)) == count);
    }

    // The default decomposition and a single rank that holds every cell lead to the same subdomains.
    TYPED_TEST(LoadBalancingRCB, subdomains_do_not_depend_on_the_start)
    {
        auto mesh = TestFixture::corner_refined_mesh();
        TestFixture::balance(mesh, lb::weight::uniform());

        auto other = TestFixture::corner_refined_mesh();
        auto u     = TestFixture::analytic_field(other);
        lb::make_load_balancer<lb::RCB>().concentrate_on(0, u);
        TestFixture::balance(other, lb::weight::uniform());
        TestFixture::expect_same_subdomain(mesh, other);
    }

    TYPED_TEST(LoadBalancingRCB, periodic_mesh)
    {
        auto mesh        = samurai::mra::make_mesh(TestFixture::cube(0., 1.),
                                            TestFixture::config(TestFixture::level, TestFixture::level).periodic(true));
        const auto stats = TestFixture::balance(mesh, lb::weight::uniform());
        EXPECT_TRUE_ALL_RANKS(stats.imbalance_after <= 0.05);
    }

    // A hole, then a missing corner: no plane falls in the void, so every rank gets cells.
    TYPED_TEST(LoadBalancingRCB, hole_and_missing_corner)
    {
        if constexpr (TestFixture::dim > 1)
        {
            for (const auto& removed : {TestFixture::cube(0.25, 0.75), TestFixture::cube(0.5, 1.)})
            {
                samurai::DomainBuilder<TestFixture::dim> domain(TestFixture::cube(0., 1.));
                domain.remove(removed);
                auto mesh        = samurai::mra::make_mesh(domain, TestFixture::config(TestFixture::level, TestFixture::level));
                const auto stats = TestFixture::balance(mesh, lb::weight::uniform());
                EXPECT_TRUE_ALL_RANKS(stats.imbalance_after <= 0.12);
                EXPECT_TRUE_ALL_RANKS(mesh.nb_cells(TestFixture::mesh_id_t::cells) > 0);
            }
        }
    }

    // Fewer points than parts, down to none: some parts stay empty, and a part never gets two points while another
    // one of its half gets none.
    TYPED_TEST(LoadBalancingRCB, more_parts_than_points)
    {
        for (const std::int64_t n : {0, 1, 2})
        {
            const auto parts = TestFixture::cut_grid(
                n,
                64,
                [](std::int64_t)
                {
                    return 0;
                },
                [](std::int64_t)
                {
                    return 1.;
                });
            std::vector<int> used;
            for (const auto& entry : parts)
            {
                used.push_back(entry.second);
            }
            std::sort(used.begin(), used.end());
            EXPECT_EQ(used.size(), static_cast<std::size_t>(std::llround(std::pow(n, TestFixture::dim))));
            EXPECT_TRUE(std::adjacent_find(used.begin(), used.end()) == used.end());
        }
    }

    // A mesh of 2^dim cells: in 1D some ranks stay empty, and the mesh is still valid.
    TYPED_TEST(LoadBalancingRCB, mesh_with_few_cells)
    {
        auto mesh = samurai::mra::make_mesh(TestFixture::cube(0., 1.), TestFixture::config(1, 1));
        auto u    = TestFixture::analytic_field(mesh);
        lb::make_load_balancer<lb::RCB>().concentrate_on(0, u);
        TestFixture::balance(mesh, lb::weight::uniform());
        const auto half = std::size_t(1) << (TestFixture::dim - 1);
        EXPECT_TRUE_ALL_RANKS(mpi::communicator{}.size() == 1 || mesh.nb_cells(TestFixture::mesh_id_t::cells) <= half);
    }

    // Nothing to balance on: every cell stays where it is.
    TYPED_TEST(LoadBalancingRCB, zero_weight_moves_nothing)
    {
        auto mesh        = TestFixture::corner_refined_mesh();
        const auto stats = TestFixture::balance(mesh,
                                                [](const auto&)
                                                {
                                                    return 0.;
                                                });
        EXPECT_TRUE_ALL_RANKS(stats.cells_migrated_out == 0);
    }
}
