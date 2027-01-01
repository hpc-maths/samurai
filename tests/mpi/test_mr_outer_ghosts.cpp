// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The ghosts outside the domain that the multiresolution adaptation reads.
//
// The adaptation computes the details from level min_level - 1 on: the
// prediction of a cell reads its neighbours, among them the ghosts outside the
// domain, also below the min level. A ghost outside the domain belongs to the
// rank whose subdomain holds the inner cell facing it (for_each_owned_outer_ghosts).
// When another rank reads such a ghost and the owner reads none of it, the
// owner must still hold it, or nobody fills it and the detail reads whatever
// the memory holds.
//
// The test fills every value but the leaves with NaN, updates the ghosts, and
// computes the details as Adapt::harten does: no detail that the criterion reads
// may be NaN. On one process, every such detail is finite.
//
// A mesh periodic in one direction only also reads out-of-domain ghosts through
// the wrap: a periodic ghost beyond the domain in the other direction is the
// image of an out-of-domain ghost, which its computing rank must hold, also when
// the reader is a neighbour through the wrap only.

#include <array>
#include <cmath>
#include <sstream>

#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/strategies/sfc.hpp>
#include <samurai/load_balancing/weight.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/mr/operators.hpp>

#include "mpi_test_utils.hpp"

namespace lb = samurai::load_balancing;

namespace
{
    class mr_outer_ghosts : public samurai_test::MpiTest
    {
    };

    constexpr std::size_t dim = 2;

    struct Case
    {
        std::size_t min_level;
        std::size_t max_level;
        bool rebalance;
        std::array<bool, dim> periodic{false, false};
        std::array<double, dim> centre{0.35, 0.4};
        double radius = 0.2;
    };

    /// The mesh adapted around a disk, near the bottom-left corner by default, as the multiresolution demos
    /// build it, on the stripes of the initial partition or rebalanced along the Hilbert curve.
    auto make_adapted_mesh(const Case& c)
    {
        auto config     = samurai::mesh_config<dim>().min_level(c.min_level).max_level(c.max_level).periodic(c.periodic);
        auto mesh       = samurai::mra::make_mesh(samurai::Box<double, dim>({0., 0.}, {1., 1.}), config);
        auto u          = samurai::make_scalar_field<double>("u", mesh);
        const auto disk = [&]()
        {
            u.resize();
            samurai::for_each_cell(mesh,
                                   [&](const auto& cell)
                                   {
                                       const auto x  = cell.center();
                                       const auto r2 = (x[0] - c.centre[0]) * (x[0] - c.centre[0])
                                                     + (x[1] - c.centre[1]) * (x[1] - c.centre[1]);
                                       u[cell] = r2 < c.radius * c.radius ? 1. : 0.;
                                   });
        };
        disk();
        samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
        auto adapt = samurai::make_MRAdapt(u);
        for (int k = 0; k < 3; ++k)
        {
            adapt(samurai::mra_config().epsilon(1e-2));
            disk();
        }
        if (c.rebalance)
        {
            auto balancer = lb::make_load_balancer<lb::SFC<lb::Hilbert>>();
            balancer.load_balance(lb::weight::uniform(), u);
        }
        return mesh;
    }

    /// The details that mr_criteria reads, computed as Adapt::harten computes them, on a smooth field whose
    /// ghosts are all NaN before the update: the first one that is NaN, or an empty string.
    template <class Mesh>
    std::string first_nan_detail(Mesh& mesh)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        auto u = samurai::make_scalar_field<double>("u", mesh);
        u.fill(std::nan(""));
        samurai::for_each_cell(mesh,
                               [&](const auto& cell)
                               {
                                   const auto x = cell.center();
                                   u[cell]      = std::sin(7. * x[0] + 1.) * std::cos(5. * x[1] - 0.3) + x[0] * x[1] * x[1];
                               });
        samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
        samurai::update_ghost_mr(u);

        auto detail = samurai::make_scalar_field<double>("detail", mesh);
        detail.fill(std::nan(""));
        const std::size_t min_level = mesh.min_level();
        const std::size_t max_level = mesh.max_level();
        for (std::size_t level = (min_level > 0 ? min_level - 1 : 0); level < max_level; ++level)
        {
            samurai::ghosts_below_cells(mesh, level).apply_op(samurai::compute_detail(detail, u));
        }

        // mr_criteria at the parents of the leaves of `level`: the details of their children, and theirs
        // above the min level
        std::ostringstream found;
        const auto check = [&](std::size_t level, int i, int j)
        {
            if (found.tellp() == 0 && std::isnan(detail(level, samurai::Interval<int>{i, i + 1}, j)[0]))
            {
                found << "detail at level " << level << ", (" << i << ", " << j << ")";
            }
        };
        for (std::size_t level = std::max<std::size_t>(min_level, 1); level <= max_level; ++level)
        {
            auto parents = samurai::intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);
            parents(
                [&](const auto& interval, const auto& index)
                {
                    for (auto i = interval.start; i < interval.end; ++i)
                    {
                        for (int dj = 0; dj < 2; ++dj)
                        {
                            for (int di = 0; di < 2; ++di)
                            {
                                check(level, 2 * i + di, 2 * index[0] + dj);
                            }
                        }
                        if (level > min_level)
                        {
                            check(level - 1, i, index[0]);
                        }
                    }
                });
        }
        return found.str();
    }

    void expect_no_nan_detail(const Case& c)
    {
        auto mesh               = make_adapted_mesh(c);
        const std::string where = first_nan_detail(mesh);
        EXPECT_TRUE_ALL_RANKS(where.empty());
        if (!where.empty())
        {
            boost::mpi::communicator world;
            ADD_FAILURE() << "rank " << world.rank() << ": NaN " << where;
        }
    }

    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_stripes)
    {
        expect_no_nan_detail({.min_level = 2, .max_level = 6, .rebalance = false});
    }

    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_from_level_0)
    {
        expect_no_nan_detail({.min_level = 1, .max_level = 5, .rebalance = false});
    }

    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_hilbert)
    {
        expect_no_nan_detail({.min_level = 2, .max_level = 6, .rebalance = true});
    }

    // Periodic across the stripes of the initial partition only: the first and the last stripes meet
    // through the wrap, and the ghosts beyond the left and right faces are out-of-domain ghosts. The disk
    // sits in a corner, near the top or the bottom face, so that one of these stripes is fine there and
    // the coarse out-of-domain ghosts it computes are read through the wrap by the other.
    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_through_the_wrap)
    {
        for (const double x : {0.05, 0.95})
        {
            expect_no_nan_detail({
                .min_level = 1,
                .max_level = 6,
                .rebalance = false,
                .periodic  = {false, true},
                .centre    = {x,     0.95}
            });
            expect_no_nan_detail({
                .min_level = 1,
                .max_level = 6,
                .rebalance = false,
                .periodic  = {false, true},
                .centre    = {x,     0.05}
            });
        }
    }

    // The same, periodic along x, on subdomains rebalanced along the Hilbert curve.
    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_through_the_wrap_hilbert)
    {
        for (const double y : {0.05, 0.95})
        {
            expect_no_nan_detail({
                .min_level = 1,
                .max_level = 6,
                .rebalance = true,
                .periodic  = {true, false},
                .centre    = {0.95, y    }
            });
            expect_no_nan_detail({
                .min_level = 1,
                .max_level = 6,
                .rebalance = true,
                .periodic  = {true, false},
                .centre    = {0.05, y    }
            });
        }
    }

    // The coarse ghosts beyond a corner, away from the disk: the ghost beyond the periodic face and the other
    // face is the image of a ghost beyond the other face only, which no detail of its own side reads.
    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_beyond_a_periodic_corner)
    {
        for (const bool rebalance : {false, true})
        {
            for (const double along_the_period : {0.2, 0.3})
            {
                expect_no_nan_detail({
                    .min_level = 1,
                    .max_level = 6,
                    .rebalance = rebalance,
                    .periodic  = {false, true            },
                    .centre    = {0.05,  along_the_period},
                    .radius    = 0.15
                });
                expect_no_nan_detail({
                    .min_level = 1,
                    .max_level = 6,
                    .rebalance = rebalance,
                    .periodic  = {true,             false},
                    .centre    = {along_the_period, 0.05 },
                    .radius    = 0.15
                });
            }
        }
    }
}
