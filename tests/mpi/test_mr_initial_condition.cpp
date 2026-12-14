// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The adaptation of a multiresolution mesh to an initial condition from a coarse mesh
// (Adapt::adapt_to_initial_condition), on several processes and on a periodic domain.
//
// On a periodic domain, a bump that crosses the corner of the domain and the same bump moved by half
// the domain in each direction must give the same mesh up to that translation: the same number of
// cells at each level. The first one is resolved only if the details, the tags and the graduation see
// through the periodic boundaries, at every level the passes go through.

#include <array>
#include <cmath>
#include <functional>
#include <vector>

#include <gtest/gtest.h>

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
    constexpr std::size_t max_level = 7;

    struct Result
    {
        std::vector<std::size_t> cells_per_level; // over all the processes
        std::size_t nb_cells        = 0;          // over all the processes
        std::size_t peak_cells      = 0;          // sum over the processes of their largest mesh
        bool max_level_exact        = true;       // on every process
        bool fields_follow_the_mesh = true;       // on every process
    };

    /// The mesh adapted to a periodic Gaussian bump centred at `centre`, built from a mesh uniform at
    /// the min level.
    Result adapt_bump(const std::array<double, dim>& centre)
    {
        auto config = samurai::mesh_config<dim>().min_level(min_level).max_level(max_level).start_level(min_level).periodic(true).disable_args_parse();
        auto mesh       = samurai::mra::make_mesh(samurai::Box<double, dim>({0., 0.}, {1., 1.}), config);
        using mesh_id_t = typename decltype(mesh)::mesh_id_t;
        auto u          = samurai::make_scalar_field<double>("u", mesh);
        auto v          = samurai::make_scalar_field<double>("v", mesh);

        // The distance to the nearest periodic image of the centre.
        auto bump = [&](const auto& cell)
        {
            const auto x = cell.center();
            double r2    = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                double dx = x[d] - centre[d];
                dx -= std::round(dx);
                r2 += dx * dx;
            }
            return std::exp(-50. * r2);
        };

        Result result;
        std::size_t peak = 0;
        auto adapt       = samurai::make_MRAdapt(u);
        auto mra_config  = samurai::mra_config().epsilon(1e-3);
        adapt.adapt_to_initial_condition(
            mra_config,
            [&](const auto& cell)
            {
                peak    = std::max(peak, mesh.nb_cells(mesh_id_t::cells));
                u[cell] = bump(cell);
                v[cell] = 2. * bump(cell);
            },
            v);

        boost::mpi::communicator world;
        for (std::size_t level = min_level; level <= max_level; ++level)
        {
            result.cells_per_level.push_back(boost::mpi::all_reduce(world, mesh[mesh_id_t::cells][level].nb_cells(), std::plus<>()));
        }
        result.nb_cells   = boost::mpi::all_reduce(world, mesh.nb_cells(mesh_id_t::cells), std::plus<>());
        result.peak_cells = boost::mpi::all_reduce(world, peak, std::plus<>());

        samurai::for_each_cell(mesh[mesh_id_t::cells][max_level],
                               [&](const auto& cell)
                               {
                                   result.max_level_exact = result.max_level_exact && u[cell] == bump(cell) && v[cell] == 2. * bump(cell);
                               });
        result.fields_follow_the_mesh = u.array().size() == mesh.nb_cells() && v.array().size() == mesh.nb_cells();
        return result;
    }

    TEST_F(mr_initial_condition, periodic_bump)
    {
        const auto across_corner = adapt_bump({0.05, 0.1});
        const auto inside        = adapt_bump({0.55, 0.6});

        EXPECT_EQ(across_corner.cells_per_level, inside.cells_per_level);
        EXPECT_GT(across_corner.cells_per_level.back(), 0);

        for (const auto* result : {&across_corner, &inside})
        {
            EXPECT_TRUE_ALL_RANKS(result->max_level_exact);
            EXPECT_TRUE_ALL_RANKS(result->fields_follow_the_mesh);
            // Far below the uniform mesh at the max level, and close to the adapted mesh.
            EXPECT_LT(result->peak_cells, (std::size_t(1) << (dim * max_level)) / 4);
            EXPECT_LE(result->peak_cells, result->nb_cells + result->nb_cells / 5);
        }
    }
}
