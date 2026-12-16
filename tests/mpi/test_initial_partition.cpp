// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The partition of a mesh built from a box or a DomainBuilder (Mesh_base::partition_mesh): every cell
// of the domain on exactly one rank, and as many cells on each rank as possible, whatever the number
// and the lengths of the intervals of the domain.

#include <algorithm>
#include <cstddef>
#include <functional>
#include <numeric>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace
{
    class initial_partition : public samurai_test::MpiTest
    {
    };

    template <std::size_t dim>
    auto config(std::size_t level)
    {
        return samurai::mesh_config<dim>().min_level(level).max_level(level).scaling_factor(1.).disable_args_parse();
    }

    // The cells of `level` are those of the domain, each on one rank, and the numbers of cells of two
    // ranks differ by one at most.
    template <class Mesh>
    void expect_balanced_partition(const Mesh& mesh, std::size_t level)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;
        mpi::communicator world;

        const auto& cells = mesh[mesh_id_t::cells][level];
        std::vector<std::size_t> counts;
        mpi::all_gather(world, cells.nb_cells(), counts);
        const auto [fewest, most] = std::minmax_element(counts.begin(), counts.end());
        EXPECT_LE(*most - *fewest, 1U) << "cells of rank 0: " << counts.front() << ", of the last rank: " << counts.back();

        const std::size_t total = std::accumulate(counts.begin(), counts.end(), std::size_t{0});
        EXPECT_EQ(total, mesh.domain(level).nb_cells());

        // the cells of the ranks cover the domain: with as many cells as the domain, no cell is on two ranks
        std::vector<int> local; // the intervals of this rank: start, end, then the indices of their row
        samurai::for_each_interval(cells,
                                   [&](std::size_t, const auto& i, const auto& index)
                                   {
                                       local.push_back(i.start);
                                       local.push_back(i.end);
                                       local.insert(local.end(), index.begin(), index.end());
                                   });
        std::vector<std::vector<int>> all;
        mpi::all_gather(world, local, all);
        typename Mesh::lcl_type gathered(level);
        constexpr std::size_t stride = Mesh::dim + 1;
        for (const auto& intervals : all)
        {
            for (std::size_t k = 0; k < intervals.size(); k += stride)
            {
                xt::xtensor_fixed<int, xt::xshape<Mesh::dim - 1>> index;
                std::copy(intervals.begin() + static_cast<long>(k + 2), intervals.begin() + static_cast<long>(k + stride), index.begin());
                gathered[index].add_interval({intervals[k], intervals[k + 1]});
            }
        }
        const typename Mesh::lca_type covered(gathered);
        EXPECT_EQ(covered.nb_cells(), mesh.domain(level).nb_cells());
        EXPECT_EQ(typename Mesh::lca_type(samurai::difference(covered, mesh.domain(level))).nb_cells(), 0U);
    }
}

// A box with fewer rows than ranks: the 2 x 2 cells of level 1 split one or two cells per rank.
TEST_F(initial_partition, box_with_fewer_rows_than_ranks)
{
    mpi::communicator world;
    if (world.size() > 4)
    {
        GTEST_SKIP() << "the box has 4 cells";
    }
    constexpr std::size_t level = 1;
    const samurai::Box<double, 2> box({0., 0.}, {1., 1.});
    const auto mesh = samurai::mra::make_mesh(box, config<2>(level));
    expect_balanced_partition(mesh, level);
}

// A hole halves the rows that cross it: counting the intervals would give the ranks of these rows
// fewer cells than the others.
TEST_F(initial_partition, domain_builder_with_rows_of_unequal_lengths)
{
    constexpr std::size_t level = 4;
    samurai::DomainBuilder<2> domain({0., 0.}, {1., 1.});
    domain.remove({0.25, 0.25}, {0.75, 0.75});
    const auto mesh = samurai::mra::make_mesh(domain, config<2>(level));
    expect_balanced_partition(mesh, level);
}

// In 1D, a hole leaves a gap in the cell indices: the cells right of it are counted from the first
// cell of the domain, not from their index.
TEST_F(initial_partition, domain_builder_with_a_hole_in_1d)
{
    constexpr std::size_t level = 4;
    samurai::DomainBuilder<1> domain({0.}, {1.});
    domain.remove({0.25}, {0.5});
    const auto mesh = samurai::mra::make_mesh(domain, config<1>(level));
    expect_balanced_partition(mesh, level);
}
