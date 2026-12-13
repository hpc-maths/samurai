// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The flux of a finite volume scheme on a domain with a hole does not depend on the partition.
//
// On a domain that is not a box, a ghost in the corner of the hole lies beyond the faces of two
// directions, and the ghost update gives it the value of the last one. Before the fluxes of a
// direction, the scheme fills these ghosts again with the B.C. of that direction
// (apply_directional_bc). The flux of a cell reads ghosts as far as its stencil reaches: when the
// boundary cell that a ghost faces is on another rank, the rank of the cell must still read the
// value of the B.C. of the direction of the flux.
//
// Oracle: every cell on rank 0, which then computes the flux with no MPI neighbour, i.e. the
// sequential result. Any other partition must reproduce it cell by cell.

#include <map>

#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/field.hpp>
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/weight.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/schemes/fv.hpp>

#include "mpi_test_utils.hpp"

namespace lb  = samurai::load_balancing;
namespace mpi = boost::mpi;

namespace
{
    using samurai_test::LambdaStrategy;

    class flux_hole : public samurai_test::MpiTest
    {
    };

    constexpr std::size_t dim   = 2;
    constexpr std::size_t level = 4;
    using Mesh                  = samurai::MRMesh<samurai::mesh_config<dim>>;
    using mesh_id_t             = Mesh::mesh_id_t;
    using key_t                 = std::array<int, 2>;

    // The cells [0, 16) x [0, 16) without the hole [4, 12) x [4, 12), split by rows between the
    // ranks before the load balancing puts them where the test wants them.
    Mesh make_mesh_with_a_hole()
    {
        mpi::communicator world;
        const int rows_per_rank = 16 / world.size() + 1;
        const int y_begin       = std::min(16, world.rank() * rows_per_rank);
        const int y_end         = std::min(16, (world.rank() + 1) * rows_per_rank);

        Mesh::cl_type cl;
        for (int y = y_begin; y < y_end; ++y)
        {
            if (y >= 4 && y < 12)
            {
                cl[level][{y}].add_interval({0, 4});
                cl[level][{y}].add_interval({12, 16});
            }
            else
            {
                cl[level][{y}].add_interval({0, 16});
            }
        }
        return samurai::mra::make_mesh(
            cl,
            samurai::mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(3).disable_args_parse());
    }

    // The same cells from a DomainBuilder: the square [0, 1)^2 without [0.25, 0.75)^2, with the
    // cells of level 4 of side 1/16, split between the ranks by the constructor.
    Mesh make_mesh_from_a_domain_builder()
    {
        samurai::DomainBuilder<dim> domain({0., 0.}, {1., 1.});
        domain.remove({0.25, 0.25}, {0.75, 0.75});
        return samurai::mra::make_mesh(
            domain,
            samurai::mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(3).scaling_factor(1.).disable_args_parse());
    }

    // A field that differs from cell to cell, so that two B.C. give two values in the corner ghosts
    double cell_value(int i, int j)
    {
        return 1. + 0.1 * i + 0.01 * j * j + 0.03 * ((i * 7 + j * 3) % 11);
    }

    template <class Field>
    void fill(Field& u)
    {
        u.fill(0);
        samurai::for_each_cell(u.mesh()[mesh_id_t::cells],
                               [&](const auto& cell)
                               {
                                   u[cell] = cell_value(cell.indices[0], cell.indices[1]);
                               });
    }

    // The convection flux of the field once the cells are where `strategy` puts them, gathered on
    // rank 0, cell by cell
    template <class Strategy, class MakeMesh = decltype(&make_mesh_with_a_hole)>
    std::map<key_t, double> flux_after(const Strategy& strategy, MakeMesh make_mesh = &make_mesh_with_a_hole)
    {
        auto mesh = make_mesh();
        auto u    = samurai::make_scalar_field<double>("u", mesh);
        fill(u);
        samurai::make_bc<samurai::Dirichlet<3>>(u, 0.);

        auto balancer = lb::make_load_balancer(lb::LoadBalanceConfig{}, strategy);
        balancer.load_balance(lb::weight::uniform(), u);

        // the same input for every partition
        fill(u);
        samurai::update_ghost_mr(u);

        const samurai::VelocityVector<dim> velocity = {1., 0.5};
        auto conv                                   = samurai::make_convection_weno5<decltype(u)>(velocity);
        auto flux                                   = samurai::make_scalar_field<double>("flux", mesh);
        flux                                        = conv(u);

        std::vector<double> local;
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](const auto& cell)
                               {
                                   local.push_back(cell.indices[0]);
                                   local.push_back(cell.indices[1]);
                                   local.push_back(flux[cell]);
                               });
        mpi::communicator world;
        std::vector<std::vector<double>> all;
        mpi::gather(world, local, all, 0);

        // a cell held by two ranks would appear twice: it is dropped, and the comparison fails
        std::map<key_t, double> values;
        std::map<key_t, int> holders;
        for (const auto& chunk : all)
        {
            for (std::size_t k = 0; k < chunk.size(); k += 3)
            {
                const key_t key{static_cast<int>(chunk[k]), static_cast<int>(chunk[k + 1])};
                values[key] = chunk[k + 2];
                ++holders[key];
            }
        }
        std::erase_if(values,
                      [&](const auto& entry)
                      {
                          return holders[entry.first] != 1;
                      });
        return values;
    }

    void expect_same_flux(const std::map<key_t, double>& oracle, const std::map<key_t, double>& test)
    {
        mpi::communicator world;
        bool same = true;
        if (world.rank() == 0)
        {
            same = oracle.size() == test.size();
            for (const auto& [key, value] : oracle)
            {
                auto it = test.find(key);
                if (it == test.end() || std::abs(it->second - value) > 1e-12 * std::max(1., std::abs(value)))
                {
                    std::cerr << "cell (" << key[0] << ", " << key[1] << "): flux " << (it == test.end() ? 0. : it->second)
                              << " instead of " << value << std::endl;
                    same = false;
                }
            }
        }
        mpi::broadcast(world, same, 0);
        EXPECT_TRUE_ALL_RANKS(same);
    }

    auto all_on_rank_0 = LambdaStrategy{[](const auto&, int, int)
                                        {
                                            return 0;
                                        }};

    auto stay_in_place = LambdaStrategy{[](const auto&, int rank, int)
                                        {
                                            return rank;
                                        }};
}

// Control: rows on each rank, so the cells of a row and the boundary cell they read the ghosts of in
// x are on the same rank.
TEST_F(flux_hole, flux_with_rows_on_each_rank_is_the_sequential_one)
{
    auto oracle = flux_after(all_on_rank_0);
    auto test   = flux_after(LambdaStrategy{[](const auto& cell, int, int size)
                                          {
                                              return static_cast<int>(cell.indices[1] * size / 16);
                                          }});
    expect_same_flux(oracle, test);
}

// The columns x < 3 on rank 0 and the others on the other ranks: the cells (1, y) and (2, y) left of
// the hole read in x the ghosts (4, y) and (5, y), which face the boundary cell (3, y) of another
// rank. Next to the corners of the hole, the ghost update gives these ghosts the value of the B.C. in
// y.
TEST_F(flux_hole, flux_with_the_boundary_cells_on_another_rank_is_the_sequential_one)
{
    auto oracle = flux_after(all_on_rank_0);
    auto test   = flux_after(LambdaStrategy{[](const auto& cell, int, int size)
                                          {
                                              return cell.indices[0] < 3 ? 0 : 1 + static_cast<int>(cell.indices[1]) % (size - 1);
                                          }});
    expect_same_flux(oracle, test);
}

// A mesh built from a DomainBuilder, with the partition of its constructor: every cell of the domain
// on exactly one rank, and the flux of a run on one rank.
TEST_F(flux_hole, flux_on_a_domain_builder_mesh_is_the_sequential_one)
{
    auto oracle = flux_after(all_on_rank_0);
    auto test   = flux_after(stay_in_place, &make_mesh_from_a_domain_builder);
    expect_same_flux(oracle, test);
}
