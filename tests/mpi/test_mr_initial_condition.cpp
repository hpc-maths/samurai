// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The adaptation of a multiresolution mesh to an initial condition (Adapt::adapt_to_initial_condition)
// on several processes and on a periodic domain: from a coarse mesh and from a mesh uniform at the max
// level, it gives the same cells and the same values, bit for bit, whatever the number of processes.
// The two starts are partitioned differently, so the cells of all the processes are compared.

#include <algorithm>
#include <array>
#include <cmath>
#include <compare>
#include <ostream>
#include <vector>

#include <gtest/gtest.h>

#include <boost/mpi.hpp>
#include <boost/serialization/vector.hpp>

#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace
{
    class mr_initial_condition : public samurai_test::MpiTest
    {
    };

    constexpr std::size_t dim       = 2;
    constexpr std::size_t min_level = 2;
    constexpr std::size_t max_level = 8;

    /// The level, the indices and the value of one cell.
    struct cell_value_t
    {
        std::size_t level = 0;
        int i             = 0;
        int j             = 0;
        double value      = 0.;

        auto operator<=>(const cell_value_t&) const = default;

        template <class Archive>
        void serialize(Archive& ar, const unsigned int /*version*/)
        {
            ar & level & i & j & value;
        }

        friend std::ostream& operator<<(std::ostream& os, const cell_value_t& c)
        {
            return os << "(" << c.level << ", " << c.i << ", " << c.j << ", " << c.value << ")";
        }
    };

    /// The cells and the values of all the processes, sorted, after the adaptation to `f` from a mesh
    /// uniform at `start_level`.
    template <class Function>
    std::vector<cell_value_t> adapt_from(std::size_t start_level, Function&& f)
    {
        auto config = samurai::mesh_config<dim>()
                          .min_level(min_level)
                          .max_level(max_level)
                          .start_level(start_level)
                          .periodic(true)
                          .disable_args_parse();
        auto mesh       = samurai::mra::make_mesh(samurai::Box<double, dim>({0., 0.}, {1., 1.}), config);
        auto u          = samurai::make_scalar_field<double>("u", mesh);
        auto adapt      = samurai::make_MRAdapt(u);
        auto mra_config = samurai::mra_config().epsilon(1e-3);
        adapt.adapt_to_initial_condition(mra_config, f);

        std::vector<cell_value_t> local;
        samurai::for_each_cell(mesh,
                               [&](const auto& cell)
                               {
                                   local.push_back({cell.level, cell.indices[0], cell.indices[1], u[cell]});
                               });
        boost::mpi::communicator world;
        std::vector<std::vector<cell_value_t>> all;
        boost::mpi::all_gather(world, local, all);
        std::vector<cell_value_t> cells;
        for (const auto& part : all)
        {
            cells.insert(cells.end(), part.begin(), part.end());
        }
        std::sort(cells.begin(), cells.end());
        return cells;
    }

    /// The square of the distance to the nearest periodic image of `centre`.
    double periodic_sq_dist(const auto& x, const std::array<double, dim>& centre)
    {
        double r2 = 0.;
        for (std::size_t d = 0; d < dim; ++d)
        {
            double dx = x[d] - centre[d];
            dx -= std::round(dx);
            r2 += dx * dx;
        }
        return r2;
    }

    TEST_F(mr_initial_condition, periodic_start_level_independence)
    {
        // A bump across the corner of the domain, seen only through the periodic boundaries, and a front.
        auto bump = [](const auto& x)
        {
            return std::exp(-50. * periodic_sq_dist(x, {0.05, 0.1}));
        };
        auto front = [](const auto& x)
        {
            return std::tanh((std::sqrt(periodic_sq_dist(x, {0.4, 0.45})) - 0.25) / 0.01);
        };

        const auto bump_from_max_level  = adapt_from(max_level, bump);
        const auto bump_from_coarse     = adapt_from(min_level, bump);
        const auto front_from_max_level = adapt_from(max_level, front);
        const auto front_from_coarse    = adapt_from(min_level, front);

        EXPECT_EQ(bump_from_coarse, bump_from_max_level);
        EXPECT_EQ(front_from_coarse, front_from_max_level);
        // The front needs the max level.
        EXPECT_TRUE(std::any_of(front_from_coarse.begin(),
                                front_from_coarse.end(),
                                [](const auto& c)
                                {
                                    return c.level == max_level;
                                }));
    }
}
