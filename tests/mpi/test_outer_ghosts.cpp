// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The ghosts outside the domain that two ranks exchange, on a domain that is not a box. A mesh built
// from a cell list under MPI has the union of the subdomains as its domain, which can have a slit
// or parts that touch along a diagonal only. The ghosts outside the domain beyond such a gap must
// not be the cells on its other side: the exchange would then write a ghost value into a cell of
// the neighbour.

#include <iostream>

#include <boost/mpi.hpp>
#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace samurai
{
    namespace
    {
        constexpr std::size_t dim   = 2;
        constexpr std::size_t level = 4;
        using mesh_t                = MRMesh<mesh_config<dim>>;
        using mesh_id_t             = mesh_t::mesh_id_t;

        class outer_ghosts : public samurai_test::MpiTest
        {
        };

        // A value per cell that differs from cell to cell
        template <class Cell>
        double cell_value(const Cell& cell)
        {
            return 100. + (cell.indices[0] * 7 + cell.indices[1] * 3) % 11;
        }

        // The ghosts outside the domain that the ranks exchange hold no cell of the domain, and a
        // ghost update leaves the values of the cells of every rank as they are.
        void exchanges_keep_the_cells(const mesh_t::cl_type& cl)
        {
            mpi::communicator world;
            auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).disable_args_parse();
            auto mesh   = mra::make_mesh(cl, config);
            ASSERT_GE(mesh.ghost_width(), 2);

            auto u = make_scalar_field<double>("u", mesh);

            bool no_cell_of_the_domain = true;
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                no_cell_of_the_domain = no_cell_of_the_domain
                                     && intersection(out_of_domain_ghosts_sent_to(level, mesh, neighbour), mesh.domain(level)).empty()
                                     && intersection(out_of_domain_ghosts_received_from(level, mesh, neighbour), mesh.domain(level)).empty();
            }
            EXPECT_TRUE_ALL_RANKS(no_cell_of_the_domain);

            u.fill(0);
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = cell_value(cell);
                          });
            make_bc<Dirichlet<1>>(u, 0.);
            update_ghost_mr(u);

            bool cells_kept = true;
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              if (u[cell] != cell_value(cell))
                              {
                                  std::cerr << "[rank " << world.rank() << "] cell (" << cell.indices[0] << ", " << cell.indices[1]
                                            << ") holds " << u[cell] << " instead of " << cell_value(cell) << std::endl;
                                  cells_kept = false;
                              }
                          });
            EXPECT_TRUE_ALL_RANKS(cells_kept);
        }
    }

    // A slit one cell wide between the subdomains of two ranks: the layers of ghosts outside the
    // domain beyond the slit are not the cells on its other side.
    TEST_F(outer_ghosts, a_slit_in_the_domain_keeps_the_cells_across_it)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "two subdomains, one on each side of the slit";
        }

        // rank 0 holds x < 8, rank 1 holds x > 8, and the column x = 8 is out of the domain for
        // y >= 2 (rank 0 holds its two first cells, which join the two sides)
        mesh_t::cl_type cl;
        for (int y = 0; y < 16; ++y)
        {
            if (world.rank() == 0)
            {
                cl[level][{y}].add_interval({0, y < 2 ? 9 : 8});
            }
            else
            {
                cl[level][{y}].add_interval({9, 16});
            }
        }
        exchanges_keep_the_cells(cl);
    }

    // Two squares of the domain one cell apart along the diagonal, one on each rank: the ghosts
    // beyond the corner of one square are not the cells of the other.
    TEST_F(outer_ghosts, a_diagonal_gap_in_the_domain_keeps_the_cells_across_it)
    {
        mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "two subdomains, one on each side of the gap";
        }

        // rank 0 holds [0, 8) x [0, 8), rank 1 holds [9, 16) x [9, 16)
        mesh_t::cl_type cl;
        const int lo = world.rank() == 0 ? 0 : 9;
        const int hi = world.rank() == 0 ? 8 : 16;
        for (int y = lo; y < hi; ++y)
        {
            cl[level][{y}].add_interval({lo, hi});
        }
        exchanges_keep_the_cells(cl);
    }
}
