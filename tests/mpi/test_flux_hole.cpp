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
#include <utility>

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
    using key_t                 = std::array<int, 3>; // level, i, j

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

    // The square [0, 12)^2 at level 3 without the hole [4, 8)^2, at the levels 3 to 5, every cell on
    // the rank `owner(level, i, j)` gives. The cells are of level 3, except the column x = 3 left of
    // the hole, split into level 4, and its cell (7, refined_row) of level 4, split into level 5. The
    // boundary cell (4, 8) of level 3 above the hole faces the top left corner of the hole; the cell
    // (7, 13) of level 4 left of the hole is three rows of level 4 below it. The hole is two cells of
    // level 3 from the sides of the square, so that the domain is nowhere thinner than the ghost width.
    template <class Owner>
    Mesh make_multilevel_mesh_with_a_hole(Owner owner, int refined_row = 12)
    {
        mpi::communicator world;
        Mesh::cl_type cl;
        auto add = [&](std::size_t l, int i, int j)
        {
            if (owner(l, i, j) == world.rank())
            {
                cl[l][{j}].add_interval({i, i + 1});
            }
        };
        for (int j = 0; j < 12; ++j)
        {
            for (int i = 0; i < 12; ++i)
            {
                const bool in_hole = i >= 4 && i < 8 && j >= 4 && j < 8;
                const bool refined = i == 3 && j >= 4 && j < 8;
                if (!in_hole && !refined)
                {
                    add(3, i, j);
                }
            }
        }
        for (int j = 8; j < 16; ++j)
        {
            for (int i = 6; i < 8; ++i)
            {
                if (i == 7 && j == refined_row)
                {
                    for (int jj = 2 * j; jj < 2 * j + 2; ++jj)
                    {
                        add(5, 2 * i, jj);
                        add(5, 2 * i + 1, jj);
                    }
                }
                else
                {
                    add(4, i, j);
                }
            }
        }
        return samurai::mra::make_mesh(
            cl,
            samurai::mesh_config<dim>().min_level(3).max_level(5).max_stencil_radius(3).scaling_factor(1.).disable_args_parse());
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

    // The values of `field` in the cells of its mesh, gathered on rank 0, cell by cell
    template <class Field>
    std::map<key_t, double> gather_cell_values(const Field& field)
    {
        const auto& mesh = field.mesh();
        std::vector<double> local;
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](const auto& cell)
                               {
                                   local.push_back(static_cast<double>(cell.level));
                                   local.push_back(cell.indices[0]);
                                   local.push_back(cell.indices[1]);
                                   local.push_back(field[cell]);
                               });
        mpi::communicator world;
        std::vector<std::vector<double>> all;
        mpi::gather(world, local, all, 0);

        // a cell held by two ranks would appear twice: it is dropped, and the comparison fails
        std::map<key_t, double> values;
        std::map<key_t, int> holders;
        for (const auto& chunk : all)
        {
            for (std::size_t k = 0; k < chunk.size(); k += 4)
            {
                const key_t key{static_cast<int>(chunk[k]), static_cast<int>(chunk[k + 1]), static_cast<int>(chunk[k + 2])};
                values[key] = chunk[k + 3];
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

        return gather_cell_values(flux);
    }

    // The square [0, 18) x [0, 16) at level 3 without the hole [4, 14) x [4, 9), five rows high, at the
    // levels 3 and 4, every cell on the rank `owner(level, i, j)` gives. The cells are of level 3,
    // except the two rows above the hole, split into level 4: the domain is nowhere thinner than the
    // ghost width.
    template <class Owner>
    Mesh make_mesh_with_a_refined_face(Owner owner)
    {
        mpi::communicator world;
        Mesh::cl_type cl;
        auto add = [&](std::size_t l, int i, int j)
        {
            if (owner(l, i, j) == world.rank())
            {
                cl[l][{j}].add_interval({i, i + 1});
            }
        };
        for (int j = 0; j < 16; ++j)
        {
            for (int i = 0; i < 18; ++i)
            {
                const bool in_hole = i >= 4 && i < 14 && j >= 4 && j < 9;
                const bool refined = i >= 4 && i < 14 && j >= 9 && j < 11;
                if (refined)
                {
                    for (int jj = 2 * j; jj < 2 * j + 2; ++jj)
                    {
                        add(4, 2 * i, jj);
                        add(4, 2 * i + 1, jj);
                    }
                }
                else if (!in_hole)
                {
                    add(3, i, j);
                }
            }
        }
        return samurai::mra::make_mesh(
            cl,
            samurai::mesh_config<dim>().min_level(3).max_level(4).max_stencil_radius(3).scaling_factor(1.).disable_args_parse());
    }

    // The convection flux of a field whose B.C. fills fewer ghost layers than the ghost width,
    // gathered on rank 0, cell by cell
    std::map<key_t, double> dirichlet_1_flux(Mesh mesh)
    {
        auto u = samurai::make_scalar_field<double>("u", mesh);
        fill(u);
        samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
        samurai::update_ghost_mr(u);

        const samurai::VelocityVector<dim> velocity = {1., -1.};
        auto conv                                   = samurai::make_convection_weno5<decltype(u)>(velocity);
        auto flux                                   = samurai::make_scalar_field<double>("flux", mesh);
        flux                                        = conv(u);

        return gather_cell_values(flux);
    }

    // Whether the cell (i, j) of `l` lies outside the square [0, width) x [0, height) of level 3
    // without the hole [hole_x0, hole_x1) x [hole_y0, hole_y1)
    bool outside_domain(std::size_t l, int i, int j, std::array<int, 6> square_and_hole)
    {
        const auto [width, height, hole_x0, hole_x1, hole_y0, hole_y1] = square_and_hole;

        const int s               = 1 << (l - 3); // cells of level l per cell of level 3
        const bool outside_square = i < 0 || i >= width * s || j < 0 || j >= height * s;
        const bool in_hole        = i >= hole_x0 * s && i < hole_x1 * s && j >= hole_y0 * s && j < hole_y1 * s;
        return outside_square || in_hole;
    }

    // The domains of make_multilevel_mesh_with_a_hole and make_mesh_with_a_refined_face
    constexpr std::array<int, 6> multilevel_domain   = {12, 12, 4, 8, 4, 8};
    constexpr std::array<int, 6> refined_face_domain = {18, 16, 4, 14, 4, 9};

    // The values that each rank holds after the ghost update in the ghosts outside the domain that the
    // flux of one of its cells reads, i.e. within the stencil radius of the cell along an axis, with
    // the B.C. of dirichlet_1_flux, gathered on rank 0. A ghost read by several ranks appears once per
    // rank.
    std::multimap<key_t, double> outer_ghosts_read_by_the_flux(Mesh mesh, std::array<int, 6> domain)
    {
        auto u = samurai::make_scalar_field<double>("u", mesh);
        fill(u);
        samurai::make_bc<samurai::Dirichlet<1>>(u, 0.);
        samurai::update_ghost_mr(u);

        constexpr int radius = 3;
        std::vector<double> local;
        samurai::for_each_cell(mesh[mesh_id_t::cells],
                               [&](const auto& cell)
                               {
                                   const int i = cell.indices[0];
                                   const int j = cell.indices[1];
                                   for (int k = -radius; k <= radius; ++k)
                                   {
                                       for (const auto& [gi, gj] : {
                                                std::pair{i + k, j    },
                                                std::pair{i,     j + k}
                                       })
                                       {
                                           if (k != 0 && outside_domain(cell.level, gi, gj, domain))
                                           {
                                               local.push_back(static_cast<double>(cell.level));
                                               local.push_back(gi);
                                               local.push_back(gj);
                                               local.push_back(u(cell.level, samurai::Interval<int>{gi, gi + 1}, gj)[0]);
                                           }
                                       }
                                   }
                               });
        mpi::communicator world;
        std::vector<std::vector<double>> all;
        mpi::gather(world, local, all, 0);
        std::multimap<key_t, double> values;
        for (const auto& chunk : all)
        {
            for (std::size_t k = 0; k < chunk.size(); k += 4)
            {
                values.emplace(key_t{static_cast<int>(chunk[k]), static_cast<int>(chunk[k + 1]), static_cast<int>(chunk[k + 2])},
                               chunk[k + 3]);
            }
        }
        return values;
    }

    // Every ghost of `test` holds the value of the same ghost in `oracle`, and `test` reads every ghost
    // `oracle` reads
    void expect_same_ghosts(const std::multimap<key_t, double>& oracle, const std::multimap<key_t, double>& test)
    {
        mpi::communicator world;
        bool same = true;
        if (world.rank() == 0)
        {
            for (const auto& [key, value] : test)
            {
                auto it = oracle.find(key);
                if (it == oracle.end() || std::abs(it->second - value) > 1e-12 * std::max(1., std::abs(it->second)))
                {
                    std::cerr << "ghost (" << key[1] << ", " << key[2] << ") of level " << key[0] << ": " << value << " instead of "
                              << (it == oracle.end() ? 0. : it->second) << std::endl;
                    same = false;
                }
            }
            for (const auto& entry : oracle)
            {
                same = same && test.contains(entry.first);
            }
        }
        mpi::broadcast(world, same, 0);
        EXPECT_TRUE_ALL_RANKS(same);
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
                    std::cerr << "cell (" << key[1] << ", " << key[2] << ") of level " << key[0] << ": flux "
                              << (it == test.end() ? 0. : it->second) << " instead of " << value << std::endl;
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

    // The owners of the cells of make_multilevel_mesh_with_a_hole: every cell on rank 0, the oracle
    int all_cells_on_rank_0(std::size_t, int, int)
    {
        return 0;
    }

    // The owners of the cells of make_multilevel_mesh_with_a_hole: the cells above the hole on rank 1,
    // those below it on rank 2 and those right of it on rank 3, when there are enough ranks
    int above_the_hole_on_rank_1(std::size_t l, int i, int j)
    {
        const int size = mpi::communicator().size();
        // the centre of the cell, in cells of level 3
        const double scale = 1. / static_cast<double>(1 << (l - 3));
        const double x     = (i + 0.5) * scale;
        const double y     = (j + 0.5) * scale;
        if (y > 8)
        {
            return 1;
        }
        if (size > 2 && y < 4)
        {
            return 2;
        }
        if (size > 3 && x > 8)
        {
            return 3;
        }
        return 0;
    }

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

// Levels 3 to 5, a B.C. of one layer for a ghost width of three, and the cells above the hole on
// rank 1 (see make_multilevel_mesh_with_a_hole). The ghost (8, 13) of level 4 right of the cell
// (7, 13) lies beyond the left face of the hole and three rows below its top face: the direction -y
// fills it last, by the prediction of its parent (4, 6) of level 3, in the second layer below the
// boundary cell (4, 8) of rank 1. When it is predicted, this parent must hold the extrapolation in
// -y, not the value the B.C. in x left there, which only the rank of the cell (7, 13) computes. The
// flux in y of the cells of level 5 below (7, 13) reads the ghost through the prediction of the
// children of (7, 13).
TEST_F(flux_hole, flux_with_a_corner_ghost_predicted_from_another_rank_is_the_sequential_one)
{
    auto oracle = dirichlet_1_flux(make_multilevel_mesh_with_a_hole(all_cells_on_rank_0));
    auto test   = dirichlet_1_flux(make_multilevel_mesh_with_a_hole(above_the_hole_on_rank_1));
    expect_same_flux(oracle, test);
}

// The partition of the previous test, with the cell (7, 14) of level 4 split instead of (7, 12): the
// cell (15, 29) of level 5 left of the hole is three rows of level 5 below its top face, whose
// boundary cell (4, 8) is of level 3. Its ghosts (16, 29) to (18, 29) lie in the layers of both faces,
// but the direction -y does not write them: it has no boundary cell at level 4 or 5 to predict or
// extrapolate them from. Only +x fills them, on the rank of the cell (15, 29): that rank computes
// them, not the rank of the boundary cell (4, 8), and the flux reads the value of +x.
TEST_F(flux_hole, outer_ghost_written_by_one_direction_only_is_the_sequential_one)
{
    constexpr int refined_row = 14;
    expect_same_ghosts(
        outer_ghosts_read_by_the_flux(make_multilevel_mesh_with_a_hole(all_cells_on_rank_0, refined_row), multilevel_domain),
        outer_ghosts_read_by_the_flux(make_multilevel_mesh_with_a_hole(above_the_hole_on_rank_1, refined_row), multilevel_domain));
    expect_same_flux(dirichlet_1_flux(make_multilevel_mesh_with_a_hole(all_cells_on_rank_0, refined_row)),
                     dirichlet_1_flux(make_multilevel_mesh_with_a_hole(above_the_hole_on_rank_1, refined_row)));
}

// The two rows above a hole five rows high split into level 4, the cells above the hole on rank 1
// (see make_mesh_with_a_refined_face). The ghosts (7, 6) to (10, 6) of level 3 lie in the third layer
// above the boundary cells (x, 3) under the hole and in the third layer below the ghosts (x, 9) of
// level 3 that cover the refined cells. The direction -y comes last, but does not write them: the
// extrapolation from these ghosts needs the whole stencil, and (x, 7) is not in the mesh, out of
// reach of the cells of level 3. The direction +y gives their value, on the rank of the cells under
// the hole, and the flux in y of these cells reads it.
TEST_F(flux_hole, outer_ghost_beyond_an_incomplete_extrapolation_stencil_is_the_sequential_one)
{
    // the cells above the hole on rank 1, and when there are enough ranks, those left of the hole on
    // rank 2 and those right of it on rank 3
    auto above_on_rank_1 = [](std::size_t l, int i, int j)
    {
        const int size = mpi::communicator().size();
        // the centre of the cell, in cells of level 3
        const double scale = 1. / static_cast<double>(1 << (l - 3));
        const double x     = (i + 0.5) * scale;
        const double y     = (j + 0.5) * scale;
        if (y > 9)
        {
            return 1;
        }
        if (size > 2 && x < 4)
        {
            return 2;
        }
        if (size > 3 && x > 14)
        {
            return 3;
        }
        return 0;
    };
    expect_same_ghosts(outer_ghosts_read_by_the_flux(make_mesh_with_a_refined_face(all_cells_on_rank_0), refined_face_domain),
                       outer_ghosts_read_by_the_flux(make_mesh_with_a_refined_face(above_on_rank_1), refined_face_domain));
    expect_same_flux(dirichlet_1_flux(make_mesh_with_a_refined_face(all_cells_on_rank_0)),
                     dirichlet_1_flux(make_mesh_with_a_refined_face(above_on_rank_1)));
}
