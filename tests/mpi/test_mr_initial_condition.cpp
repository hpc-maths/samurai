// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The adaptation of a multiresolution mesh to an initial condition (Adapt::adapt_to_initial_condition)
// with MPI: the result does not depend on the number of processes, and the blocks are refused.

#include <cmath>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <boost/mpi.hpp>

#include <samurai/bc.hpp>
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

    double initial_condition(const auto& x)
    {
        return std::exp(-50. * ((x[0] - 0.4) * (x[0] - 0.4) + (x[1] - 0.45) * (x[1] - 0.45))) + std::tanh((x[0] - 0.71) / 0.01);
    }

    auto make_mesh(bool periodic)
    {
        auto config = samurai::mesh_config<dim>()
                          .min_level(min_level)
                          .max_level(max_level)
                          .start_level(min_level)
                          .periodic(periodic)
                          .disable_args_parse();
        return samurai::mra::make_mesh(samurai::Box<double, dim>({0., 0.}, {1., 1.}), config);
    }

    // A field on `mesh`, with a Dirichlet condition when the mesh is not periodic.
    auto make_field(auto& mesh)
    {
        auto u = samurai::make_scalar_field<double>("u", mesh);
        if (!mesh.is_periodic())
        {
            samurai::make_bc<samurai::Dirichlet<1>>(u, 1.);
        }
        return u;
    }

    // Mixes the level and the indices of a cell into 64 bits (splitmix64).
    std::uint64_t cell_hash(std::size_t level, const auto& indices)
    {
        std::uint64_t h = level;
        for (std::size_t d = 0; d < dim; ++d)
        {
            h = h * 0x9e3779b97f4a7c15ULL + static_cast<std::uint64_t>(static_cast<std::int64_t>(indices[d]));
            h ^= h >> 30;
            h *= 0xbf58476d1ce4e5b9ULL;
            h ^= h >> 27;
            h *= 0x94d049bb133111ebULL;
            h ^= h >> 31;
        }
        return h;
    }

    // The cells of all the processes, as a number of cells per level and a sum of cell hashes: both are
    // sums, so they do not depend on how the cells are spread over the processes.
    struct mesh_fingerprint
    {
        std::vector<std::size_t> cells_per_level;
        std::uint64_t hash_sum;
    };

    mesh_fingerprint fingerprint(const auto& mesh)
    {
        boost::mpi::communicator world;
        std::vector<std::size_t> local(max_level + 1, 0);
        std::uint64_t local_hash = 0;
        samurai::for_each_cell(mesh,
                               [&](const auto& cell)
                               {
                                   ++local[cell.level];
                                   local_hash += cell_hash(cell.level, cell.indices);
                               });
        mesh_fingerprint global{std::vector<std::size_t>(max_level + 1, 0), 0};
        boost::mpi::all_reduce(world, local.data(), static_cast<int>(local.size()), global.cells_per_level.data(), std::plus<>());
        global.hash_sum = boost::mpi::all_reduce(world, local_hash, std::plus<>());
        return global;
    }

    // Whether each cell holds the field projection of the values at the centres of its descendants of
    // the max level, summed in the order of detail::project_cell: a check local to each process.
    bool values_are_projections_of_the_centre_values(const auto& u)
    {
        const auto& mesh     = u.mesh();
        using cell_t         = typename std::decay_t<decltype(mesh)>::cell_t;
        using indices_t      = typename cell_t::indices_t;
        const auto origin    = mesh.origin_point();
        const double scaling = mesh.scaling_factor();

        auto value = [&](auto&& self, std::size_t level, const indices_t& indices) -> double
        {
            if (level == max_level)
            {
                return initial_condition(cell_t(origin, scaling, level, indices, 0).center());
            }
            auto child = [&](int di, int dj)
            {
                indices_t c = 2 * indices;
                c[0] += di;
                c[1] += dj;
                return self(self, level + 1, c);
            };
            return ((child(0, 0) + child(1, 0)) + (child(0, 1) + child(1, 1))) * 0.25;
        };

        bool exact = true;
        samurai::for_each_cell(mesh,
                               [&](const auto& cell)
                               {
                                   exact = exact && u[cell] == value(value, cell.level, cell.indices);
                               });
        boost::mpi::communicator world;
        return boost::mpi::all_reduce(world, exact, std::logical_and<>());
    }

    // The automatic layout builds the uniform mesh at the max level, distributed over the processes. The
    // expected cells were computed with one process; the test runs with 1 to 4.
    TEST_F(mr_initial_condition, result_does_not_depend_on_the_number_of_processes)
    {
        struct expected_t
        {
            bool periodic;
            std::vector<std::size_t> cells_per_level;
            std::uint64_t hash_sum;
        };

        const std::vector<expected_t> expected{
            {true,  {0, 0, 0, 0, 6, 345, 1771, 3396},  17497379735968682136ULL},
            {false, {0, 0, 0, 0, 32, 233, 1771, 3524}, 278280491681508324ULL  },
        };
        for (const auto& e : expected)
        {
            auto mesh       = make_mesh(e.periodic);
            auto u          = make_field(mesh);
            auto mra_config = samurai::mra_config().epsilon(1e-3);
            samurai::make_MRAdapt(u).adapt_to_initial_condition(mra_config,
                                                                [](const auto& x)
                                                                {
                                                                    return initial_condition(x);
                                                                });
            const auto result = fingerprint(u.mesh());
            EXPECT_EQ(result.cells_per_level, e.cells_per_level) << "periodic " << e.periodic;
            EXPECT_EQ(result.hash_sum, e.hash_sum) << "periodic " << e.periodic;
            EXPECT_TRUE(values_are_projections_of_the_centre_values(u)) << "periodic " << e.periodic;
        }
    }

    // A layout set by the caller is refused on every process before any communication, so that none
    // waits for another; with one process, it runs.
    TEST_F(mr_initial_condition, blocks_are_refused_with_several_processes)
    {
        auto mesh       = make_mesh(true);
        auto u          = make_field(mesh);
        auto mra_config = samurai::mra_config().epsilon(1e-3);
        auto f          = [](const auto& x)
        {
            return initial_condition(x);
        };
        constexpr samurai::initial_condition_blocks blocks{.level = 2, .depth = 3};

        boost::mpi::communicator world;
        if (world.size() > 1)
        {
            bool throws = false;
            try
            {
                samurai::make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            }
            catch (const std::invalid_argument&)
            {
                throws = true;
            }
            EXPECT_TRUE(boost::mpi::all_reduce(world, throws, std::logical_and<>()));
        }
        else
        {
            samurai::make_MRAdapt(u).adapt_to_initial_condition(mra_config, f, blocks);
            EXPECT_TRUE(values_are_projections_of_the_centre_values(u));
        }
    }
}
