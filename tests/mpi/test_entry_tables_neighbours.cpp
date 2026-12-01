// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The entry tables recorded on the copies of the neighbour meshes are dropped
// when an update receives those copies again: the next call records them from
// the received cells.

#include <cstddef>
#include <type_traits>

#include <gtest/gtest.h>

#include <samurai/mr/mesh.hpp>
#include <samurai/tables.hpp>

namespace samurai
{
    namespace
    {
        // How many times the set function below was called.
        std::size_t n_builds = 0;

        auto all_cells = stencil_table(
            [](const auto& m, std::size_t level)
            {
                using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                ++n_builds;
                return self(m[m_id_t::cells][level]);
        },
            Stencil<1, 2>{{0, 0}});
    }

    TEST(entry_tables_mpi, neighbour_tables_dropped_when_received_again)
    {
        auto config      = mesh_config<2>().min_level(4).max_level(4).disable_args_parse();
        auto mesh        = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), config);
        using mesh_id_t  = typename decltype(mesh)::mesh_id_t;
        const auto level = mesh.max_level();

        auto record_on_neighbours = [&]()
        {
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                for_each_entry(neighbour.mesh, all_cells(level), [](const auto&) {});
            }
        };

        const std::size_t n_neighbours = mesh.mpi_neighbourhood().size();
        n_builds                       = 0;
        record_on_neighbours();
        record_on_neighbours(); // read back, not recorded again
        EXPECT_EQ(n_builds, n_neighbours);

        mesh.update_mesh_neighbour();
        record_on_neighbours();
        EXPECT_EQ(n_builds, 2 * n_neighbours);

        mesh.update_neighbour_subdomain();
        record_on_neighbours();
        EXPECT_EQ(n_builds, 3 * n_neighbours);

        mesh.update_meshid_neighbour(mesh_id_t::cells);
        record_on_neighbours();
        EXPECT_EQ(n_builds, 4 * n_neighbours);
    }
}
