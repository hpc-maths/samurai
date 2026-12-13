// Copyright 2018-2025 the samurai's authors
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

    /// The mesh adapted around a disk near the bottom-left corner, as the multiresolution demos build it,
    /// on the stripes of the initial partition or rebalanced along the Hilbert curve.
    auto make_adapted_mesh(std::size_t min_level, std::size_t max_level, bool rebalance)
    {
        auto config     = samurai::mesh_config<dim>().min_level(min_level).max_level(max_level);
        auto mesh       = samurai::mra::make_mesh(samurai::Box<double, dim>({0., 0.}, {1., 1.}), config);
        auto u          = samurai::make_scalar_field<double>("u", mesh);
        const auto disk = [&]()
        {
            u.resize();
            samurai::for_each_cell(mesh,
                                   [&](const auto& cell)
                                   {
                                       const auto x  = cell.center();
                                       const auto r2 = (x[0] - 0.35) * (x[0] - 0.35) + (x[1] - 0.4) * (x[1] - 0.4);
                                       u[cell]       = r2 < 0.2 * 0.2 ? 1. : 0.;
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
        if (rebalance)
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

    void expect_no_nan_detail(std::size_t min_level, std::size_t max_level, bool rebalance)
    {
        auto mesh               = make_adapted_mesh(min_level, max_level, rebalance);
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
        expect_no_nan_detail(2, 6, false);
    }

    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_from_level_0)
    {
        expect_no_nan_detail(1, 5, false);
    }

    TEST_F(mr_outer_ghosts, details_read_filled_ghosts_hilbert)
    {
        expect_no_nan_detail(2, 6, true);
    }
}
