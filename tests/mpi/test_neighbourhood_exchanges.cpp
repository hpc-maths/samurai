// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The exchanges restricted to the neighbourhood: the boxes the ranks decide from, the meshes they
// send each other, the plan of the ghost exchanges, and load balancing on top of them.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/mpi/collectives.hpp>
#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/algorithm/update.hpp>
#include <samurai/arguments.hpp>
#include <samurai/bc.hpp>
#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/load_balancing/graph.hpp>
#include <samurai/load_balancing/load_balancer.hpp>
#include <samurai/load_balancing/strategies/diffusion.hpp>
#include <samurai/load_balancing/weight.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/stencil_field.hpp>
#include <samurai/tables.hpp>

#include "lambda_strategy.hpp"
#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace samurai
{
    namespace
    {
        constexpr std::size_t dim = 2;
        using mesh_t              = MRMesh<mesh_config<dim>>;
        using mesh_id_t           = mesh_t::mesh_id_t;
        using ca_t                = mesh_t::ca_type;
        using cl_t                = mesh_t::cl_type;

        class neighbourhood_exchanges : public samurai_test::MpiTest
        {
          protected:

            static mesh_t make_mesh(std::size_t min_level, std::size_t max_level)
            {
                auto config = mesh_config<dim>().min_level(min_level).max_level(max_level).disable_args_parse();
                return mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
            }
        };

        // On a uniform mesh of the periodic unit square at `level`, every ghost holds, after
        // update_ghost_mr, the value of the cell it wraps to: directly, through the wrap and through the
        // corners.
        void expect_ghosts_hold_the_cells_they_wrap_to(mesh_t& mesh, std::size_t level)
        {
            const int n = 1 << level;
            auto u      = make_scalar_field<double>("u", mesh);
            u.fill(std::nan(""));
            const auto value_at = [n](int i, int j)
            {
                const int wrapped_i = ((i % n) + n) % n;
                const int wrapped_j = ((j % n) + n) % n;
                return static_cast<double>(wrapped_i + n * wrapped_j);
            };
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              u[cell] = value_at(cell.indices[0], cell.indices[1]);
                          });
            update_ghost_mr(u);

            bool every_ghost_wraps = true;
            for_each_cell(mesh[mesh_id_t::reference][level],
                          [&](const auto& cell)
                          {
                              every_ghost_wraps = every_ghost_wraps && u[cell] == value_at(cell.indices[0], cell.indices[1]);
                          });
            EXPECT_TRUE_ALL_RANKS(every_ghost_wraps);
        }

        template <class A, class B>
        bool same_cells(const A& a, const B& b)
        {
            return difference(a, b).empty() && difference(b, a).empty();
        }

        // Whether two meshes have the same subdomain at every level, with the same boxes
        bool same_subdomain(const mesh_t& a, const mesh_t& b)
        {
            for (std::size_t level = 0; level <= a.max_level(); ++level)
            {
                if (!(a.subdomain(level) == b.subdomain(level)))
                {
                    return false;
                }
            }
            if (a.subdomain_boxes().size() != b.subdomain_boxes().size())
            {
                return false;
            }
            for (std::size_t level = 0; level < a.subdomain_boxes().size(); ++level)
            {
                if (a.subdomain_boxes()[level].lo != b.subdomain_boxes()[level].lo
                    || a.subdomain_boxes()[level].hi != b.subdomain_boxes()[level].hi)
                {
                    return false;
                }
            }
            return true;
        }

        // The ranks of the neighbourhood and the boxes of the neighbours of a mesh
        std::vector<long long> neighbourhood_summary(const mesh_t& mesh)
        {
            std::vector<long long> summary;
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                summary.push_back(neighbour.rank);
                for (const auto& box : neighbour.boxes)
                {
                    summary.insert(summary.end(), box.lo.begin(), box.lo.end());
                    summary.insert(summary.end(), box.hi.begin(), box.hi.end());
                }
            }
            return summary;
        }

        // A periodic mesh adapted to a bump centred on the corner of the domain, so that its finest cells
        // meet through the wrap in every direction
        template <std::size_t d>
        MRMesh<mesh_config<d>> periodic_adapted_mesh(std::size_t min_level, std::size_t max_level)
        {
            auto config = mesh_config<d>().min_level(min_level).max_level(max_level).periodic(true).disable_args_parse();
            xt::xtensor_fixed<double, xt::xshape<d>> lo;
            xt::xtensor_fixed<double, xt::xshape<d>> hi;
            lo.fill(0.);
            hi.fill(1.);
            auto mesh  = mra::make_mesh(Box<double, d>(lo, hi), config);
            auto u     = make_scalar_field<double>("u", mesh);
            auto adapt = make_MRAdapt(u);
            for (int k = 0; k < 3; ++k)
            {
                u.resize();
                for_each_cell(mesh,
                              [&](const auto& cell)
                              {
                                  double r2 = 0.;
                                  for (std::size_t c = 0; c < d; ++c)
                                  {
                                      const double x = std::min(cell.center(c), 1. - cell.center(c)); // distance to the corner, wrapped
                                      r2 += x * x;
                                  }
                                  u[cell] = r2 < 0.04 ? 1. : 0.;
                              });
                adapt(mra_config().epsilon(1e-2));
            }
            return mesh;
        }

        // A mesh of the unit square, whose cells in each column of cells of `min_level` are at the level
        // that `level_of(column)` gives
        template <class LevelOf>
        mesh_t mesh_with_levels_by_column(std::size_t min_level, std::size_t max_level, bool periodic, const LevelOf& level_of)
        {
            const Box<double, dim> box({0., 0.}, {1., 1.});
            auto coarse = mra::make_mesh(box, mesh_config<dim>().min_level(min_level).max_level(min_level).disable_args_parse());

            cl_t cells;
            for_each_cell(coarse[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              const std::size_t level = level_of(cell.indices[0]);
                              const int children      = 1 << (level - min_level);
                              const int i             = cell.indices[0] * children;
                              const int j             = cell.indices[1] * children;
                              for (int row = j; row < j + children; ++row)
                              {
                                  cells[level][{row}].add_interval({i, i + children});
                              }
                          });
            auto config = mesh_config<dim>().min_level(min_level).max_level(max_level).periodic(periodic).disable_args_parse();
            return mra::make_mesh(cells, config);
        }

        // Gives each cell to the rank `rank_of(cell, size)`
        template <class RankOf>
        void distribute(mesh_t& mesh, const RankOf& rank_of)
        {
            auto u        = make_scalar_field<double>("u", mesh, 0.);
            auto balancer = load_balancing::make_load_balancer(load_balancing::LoadBalanceConfig{},
                                                               samurai_test::LambdaStrategy{[&](const auto& cell, int, int size)
                                                                                            {
                                                                                                return rank_of(cell, size);
                                                                                            }});
            balancer.load_balance(load_balancing::weight::uniform(), u);
        }

        std::vector<int> neighbour_ranks(const mesh_t& mesh)
        {
            std::vector<int> ranks;
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                ranks.push_back(neighbour.rank);
            }
            std::sort(ranks.begin(), ranks.end());
            return ranks;
        }

        // The neighbourhood misses no rank within the reach, keeps none beyond the reach by more than
        // two cells of the coarsest level (the reach is 12 of them here), and two ranks agree on whether they are neighbours.
        void expect_neighbours_are_the_ranks_within_reach(const mesh_t& mesh)
        {
            mpi::communicator world;
            std::vector<mesh_t::lca_type> subdomains;
            std::vector<double> reaches;
            mpi::all_gather(world, mesh.subdomain(), subdomains);
            mpi::all_gather(world, mesh.ghost_physical_reach(), reaches);

            const auto domain_min = mesh.domain_min_indices();
            const auto domain_max = mesh.domain_max_indices();
            const int images      = mesh.is_periodic() ? 1 : 0;
            const auto me         = static_cast<std::size_t>(world.rank());

            // The ranks whose subdomain is less than `factor` times the largest of the two ghost reaches
            // away, directly or through the wrap of the domain when the mesh is periodic.
            // Everything is compared at the max level.
            const auto ranks_within = [&](double factor)
            {
                std::vector<int> ranks;
                for (std::size_t other = 0; other < subdomains.size(); ++other)
                {
                    const double reach = factor * std::max(reaches[me], reaches[other]);
                    const int width    = static_cast<int>(std::ceil(reach / mesh.cell_length(mesh.max_level())));
                    bool within        = false;
                    for (int i = -images; i <= images; ++i)
                    {
                        for (int j = -images; j <= images; ++j)
                        {
                            const xt::xtensor_fixed<int, xt::xshape<dim>> shift{i * (domain_max[0] - domain_min[0]),
                                                                                j * (domain_max[1] - domain_min[1])};
                            within = within
                                  || !intersection(nestedExpand(subdomains[me], width), translate(subdomains[other], shift)).empty();
                        }
                    }
                    if (within && other != me)
                    {
                        ranks.push_back(static_cast<int>(other));
                    }
                }
                return ranks;
            };
            const auto found                 = neighbour_ranks(mesh);
            const auto within_reach          = ranks_within(1.);
            const auto within_allowed_excess = ranks_within(1. + 2. / 12);
            EXPECT_TRUE_ALL_RANKS(std::includes(found.begin(), found.end(), within_reach.begin(), within_reach.end()));
            EXPECT_TRUE_ALL_RANKS(std::includes(within_allowed_excess.begin(), within_allowed_excess.end(), found.begin(), found.end()));

            std::vector<std::vector<int>> all_found;
            mpi::all_gather(world, found, all_found);
            EXPECT_TRUE_ALL_RANKS(std::all_of(found.begin(),
                                              found.end(),
                                              [&](int other)
                                              {
                                                  const auto& theirs = all_found[static_cast<std::size_t>(other)];
                                                  return std::binary_search(theirs.begin(), theirs.end(), world.rank());
                                              }));
        }

        // The mesh of the same cells and the same subdomains, whose ghosts are built with every other rank
        // as a neighbour: no ghost reach is involved. A mesh keeps the neighbourhood of the mesh it is
        // built from when its subdomain is the same: it is given one with every rank.
        mesh_t mesh_with_every_rank_as_neighbour(const mesh_t& mesh)
        {
            mpi::communicator world;
            std::vector<mesh_t> meshes;
            mpi::all_gather(world, mesh, meshes);

            mesh_t reference = mesh;
            reference.mpi_neighbourhood().clear();
            for (int rank = 0; rank < world.size(); ++rank)
            {
                if (rank != world.rank())
                {
                    auto& neighbour = reference.mpi_neighbourhood().emplace_back(rank);
                    neighbour.mesh  = meshes[static_cast<std::size_t>(rank)];
                    ca_t subdomains;
                    for (std::size_t level = 0; level <= mesh.max_level(); ++level)
                    {
                        subdomains[level] = neighbour.mesh.subdomain(level);
                    }
                    neighbour.boxes = level_bounding_boxes(subdomains);
                }
            }
            return {mesh[mesh_id_t::cells], reference};
        }

        // Whether two meshes hold the same cells and the same ghosts
        bool same_cells_at_every_level(const mesh_t& a, const mesh_t& b)
        {
            for (std::size_t level = 0; level <= a.max_level(); ++level)
            {
                if (!same_cells(a[mesh_id_t::reference][level], b[mesh_id_t::reference][level]))
                {
                    return false;
                }
            }
            return true;
        }

        // The number of cells that this rank exchanges with `rank`, of every kind and at every level
        std::size_t nb_cells_exchanged_with(const mesh_t& mesh, int rank)
        {
            std::size_t nb_cells = 0;
            for (std::size_t level = 0; level <= mesh.max_level(); ++level)
            {
                for (const auto& exchange : mesh.exchange_plan().at(level))
                {
                    if (exchange.rank == rank)
                    {
                        nb_cells += exchange.received_interface.cells + exchange.received_out_of_domain_ghosts.cells
                                  + exchange.sent_interface.cells + exchange.sent_out_of_domain_ghosts.cells;
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            nb_cells += exchange.received_periodic_ghosts[d].cells + exchange.sent_periodic_images[d].cells;
                        }
                    }
                }
            }
            return nb_cells;
        }

        // Whether the first and the last ranks are neighbours; the same answer on every rank
        bool first_and_last_ranks_are_neighbours(const mesh_t& mesh)
        {
            mpi::communicator world;
            const auto found = neighbour_ranks(mesh);
            bool neighbours  = std::binary_search(found.begin(), found.end(), world.size() - 1);
            mpi::broadcast(world, neighbours, 0);
            return neighbours;
        }

        // The levels of the tests of the neighbourhood with levels far apart, and the ghost reach of a
        // rank that owns cells of the coarsest one, for the default stencil radii. Lengths are counted in
        // cells of the max level.
        constexpr std::size_t far_min_level     = 5;
        constexpr std::size_t far_max_level     = 9;
        constexpr int max_cells_per_coarse_cell = 1 << (far_max_level - far_min_level);
        constexpr int coarse_columns            = 1 << far_min_level;
        constexpr int coarse_reach              = 12 * max_cells_per_coarse_cell;
        constexpr int largest_excess            = 2 * max_cells_per_coarse_cell;

        // The centre of a cell along the direction d, in cells of the max level
        template <class Cell>
        double fine_center(const Cell& cell, std::size_t d)
        {
            return cell.center(d) * (1 << far_max_level);
        }

        mesh_t refined_mesh()
        {
            return samurai_test::make_locally_refined_mesh<mesh_t>(Box<double, dim>({0., 0.}, {1., 1.}),
                                                                   5,
                                                                   [](const auto& cell)
                                                                   {
                                                                       return cell.center(0) < 0.6 && cell.center(1) < 0.4;
                                                                   });
        }

        // A value per cell that differs from cell to cell and that every value type holds exactly
        template <class Cell>
        int cell_value(const Cell& cell)
        {
            return (cell.indices[0] * 7 + cell.indices[1] * 3 + static_cast<int>(cell.level)) % 11;
        }

        // A scalar field and a field of three components of type T on a mesh, with boundary conditions
        template <class T>
        struct fields_on_a_mesh
        {
            mesh_t mesh;
            ScalarField<mesh_t, T> u;
            VectorField<mesh_t, T, 3> v;

            explicit fields_on_a_mesh(mesh_t&& m)
                : mesh(std::move(m))
                , u("u", mesh)
                , v("v", mesh)
            {
                u.fill(0);
                v.fill(0);
                for_each_cell(mesh[mesh_id_t::cells],
                              [&](const auto& cell)
                              {
                                  u[cell] = static_cast<T>(cell_value(cell));
                                  for (std::size_t c = 0; c < 3; ++c)
                                  {
                                      v[cell][c] = static_cast<T>(cell_value(cell) * static_cast<int>(c + 1));
                                  }
                              });
                make_bc<Dirichlet<1>>(u, T{0});
                make_bc<Dirichlet<1>>(v, T{0}, T{0}, T{0});
            }
        };

        // A field of tags of type T on a mesh
        template <class T>
        struct tags_on_a_mesh
        {
            mesh_t mesh;
            ScalarField<mesh_t, T> tag;

            explicit tags_on_a_mesh(mesh_t&& m)
                : mesh(std::move(m))
                , tag("tag", mesh)
            {
                tag.fill(0);
                for_each_cell(mesh[mesh_id_t::cells],
                              [&](const auto& cell)
                              {
                                  tag[cell] = static_cast<T>(1 << (cell_value(cell) % 5));
                              });
            }
        };

        // The values of a field at every cell of the reference mesh, ghosts included, as doubles
        template <class Field>
        std::vector<double> reference_values(const Field& f)
        {
            std::vector<double> values;
            for_each_cell(f.mesh()[mesh_id_t::reference],
                          [&](const auto& cell)
                          {
                              if constexpr (Field::n_comp == 1)
                              {
                                  values.push_back(static_cast<double>(f[cell]));
                              }
                              else
                              {
                                  for (std::size_t c = 0; c < Field::n_comp; ++c)
                                  {
                                      values.push_back(static_cast<double>(f[cell][c]));
                                  }
                              }
                          });
            return values;
        }

        bool close(const std::vector<double>& a, const std::vector<double>& b, double tolerance)
        {
            if (a.size() != b.size())
            {
                return false;
            }
            for (std::size_t k = 0; k < a.size(); ++k)
            {
                // the ghosts of a field filled with zeros hold NaN where nothing filled them: compare them too
                const bool both_nan = std::isnan(a[k]) && std::isnan(b[k]);
                if (!both_nan && !(std::abs(a[k] - b[k]) <= tolerance * (1. + std::abs(b[k]))))
                {
                    return false;
                }
            }
            return true;
        }
    }

    // Every rank holds the boxes of the subdomains of its neighbours that the neighbours hold of
    // themselves, and both ranks of a pair decide the same from them.
    TEST_F(neighbourhood_exchanges, neighbour_boxes_are_the_boxes_of_the_neighbours)
    {
        auto mesh = make_mesh(3, 5);
        mpi::communicator world;

        // send the boxes flat
        std::vector<long long> flat;
        for (const auto& box : mesh.subdomain_boxes())
        {
            flat.insert(flat.end(), box.lo.begin(), box.lo.end());
            flat.insert(flat.end(), box.hi.begin(), box.hi.end());
        }
        std::vector<std::vector<long long>> all_flat;
        mpi::all_gather(world, flat, all_flat);

        EXPECT_EQ(mesh.subdomain_boxes().size(), ca_t::max_size + 1);
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            const auto& theirs = all_flat[static_cast<std::size_t>(neighbour.rank)];
            ASSERT_EQ(neighbour.boxes.size() * 6, theirs.size());
            LevelBoundingBoxes their_own(neighbour.boxes.size());
            for (std::size_t level = 0; level < neighbour.boxes.size(); ++level)
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    EXPECT_EQ(neighbour.boxes[level].lo[k], theirs[6 * level + k]);
                    EXPECT_EQ(neighbour.boxes[level].hi[k], theirs[6 * level + 3 + k]);
                    their_own[level].lo[k] = theirs[6 * level + k];
                    their_own[level].hi[k] = theirs[6 * level + 3 + k];
                }
            }
            // the neighbour reaches the same decisions from its own boxes and the copy it holds of mine,
            // in a domain periodic or not
            LevelPeriods periodic(ca_t::max_size + 1);
            for (std::size_t level = 0; level < periodic.size(); ++level)
            {
                periodic[level] = {1LL << level, 1LL << level, 0};
            }
            for (const auto& periods : {LevelPeriods{}, periodic})
            {
                for (const long long margin : {1LL, 3LL, 10LL, 100LL})
                {
                    const auto mine  = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), margin, periods);
                    const auto other = mine.of_neighbour(their_own);
                    for (std::size_t level = 0; level < neighbour.boxes.size(); ++level)
                    {
                        EXPECT_EQ(mine.exchanges_with(neighbour.boxes, level), other.exchanges_with(mesh.subdomain_boxes(), level));
                        EXPECT_EQ(mine.shares_cells_with(neighbour.boxes, level), other.shares_cells_with(mesh.subdomain_boxes(), level));
                    }
                }
            }
        }
    }

    TEST_F(neighbourhood_exchanges, a_restricted_scope_needs_a_margin)
    {
        EXPECT_THROW(NeighbourhoodScope<dim>::restricted({}, 0), std::invalid_argument);
        EXPECT_FALSE(NeighbourhoodScope<dim>::full().is_restricted());
    }

    // The scope is restricted with periodicity as without, and the neighbour copies are cut to it
    TEST_F(neighbourhood_exchanges, the_scope_is_restricted_with_periodicity_too)
    {
        auto mesh = make_mesh(3, 5);
        EXPECT_TRUE(mesh.neighbourhood_scope().is_restricted());
        EXPECT_EQ(mesh.neighbourhood_scope().margin(), mesh.neighbourhood_margin());
        EXPECT_TRUE(mesh.level_periods().empty());

        auto config   = mesh_config<dim>().min_level(3).max_level(5).periodic(true).disable_args_parse();
        auto periodic = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        EXPECT_TRUE(periodic.neighbourhood_scope().is_restricted());
        EXPECT_TRUE_ALL_RANKS(periodic.mpi_neighbourhood().empty() || periodic.neighbour_meshes_extent() == NeighbourMeshExtent::halo);
        // the period of the unit square is its extent in cells of each level
        ASSERT_EQ(periodic.level_periods().size(), ca_t::max_size + 1);
        for (std::size_t level = 0; level <= 5; ++level)
        {
            EXPECT_EQ(periodic.level_periods()[level][0], 1LL << level);
            EXPECT_EQ(periodic.level_periods()[level][1], 1LL << level);
        }

        // periodic in x only
        auto config_x   = mesh_config<dim>().min_level(3).max_level(5).periodic({true, false}).disable_args_parse();
        auto periodic_x = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config_x);
        EXPECT_EQ(periodic_x.level_periods()[5][0], 32);
        EXPECT_EQ(periodic_x.level_periods()[5][1], 0);
    }

    // The first and the last subdomains of rows that cover a periodic domain meet through the wrap, and
    // exchange there; with two ranks, they also meet directly. The ghosts of a uniform mesh then hold
    // the values of the cells they wrap to, directly, through the wrap and through the corners.
    TEST_F(neighbourhood_exchanges, subdomains_exchange_through_the_wrap)
    {
        mpi::communicator world;
        constexpr std::size_t level = 5;
        auto config                 = mesh_config<dim>().min_level(level).max_level(level).periodic(true).disable_args_parse();
        auto mesh                   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        ASSERT_TRUE(mesh.neighbourhood_scope().is_restricted());

        // the subdomains are rows of the domain: the first one and the last one are far apart directly
        // when there are more than two, and meet through the wrap
        const int first = 0;
        const int last  = world.size() - 1;
        if (world.rank() == first || world.rank() == last)
        {
            const int other = world.rank() == first ? last : first;
            bool found      = false;
            for (const auto& exchange : mesh.exchange_plan().at(level))
            {
                if (exchange.rank != other)
                {
                    continue;
                }
                found = true;
                EXPECT_GT(exchange.received_periodic_ghosts[1].cells, 0U);
                EXPECT_EQ(exchange.received_periodic_ghosts[1].cells, exchange.sent_periodic_images[1].cells);
                // two ranks: the direct interface too
                EXPECT_EQ(exchange.received_interface.cells > 0, world.size() == 2);
            }
            EXPECT_TRUE(found) << "rank " << world.rank() << " does not exchange with rank " << other << " through the wrap";
        }

        expect_ghosts_hold_the_cells_they_wrap_to(mesh, level);
    }

    // A mesh made periodic after it was built, by changing the periodicity of its configuration and
    // building it again from its own cells, finds the ranks it meets through the wrap: its periodic
    // ghosts hold the values of the cells they wrap to. With more than two ranks, the first and the
    // last rows only meet through the wrap, so they are not neighbours in the mesh built first.
    TEST_F(neighbourhood_exchanges, a_mesh_made_periodic_afterwards_exchanges_through_the_wrap)
    {
        constexpr std::size_t level = 5;
        auto config                 = mesh_config<dim>().min_level(level).max_level(level).disable_args_parse();
        auto mesh                   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        mesh.cfg().periodic(true);
        mesh = {mesh[mesh_id_t::cells], mesh};

        auto periodic_config = mesh_config<dim>().min_level(level).max_level(level).periodic(true).disable_args_parse();
        auto periodic_mesh   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), periodic_config);
        EXPECT_TRUE_ALL_RANKS(neighbourhood_summary(mesh) == neighbourhood_summary(periodic_mesh));

        expect_ghosts_hold_the_cells_they_wrap_to(mesh, level);
    }

    // A mesh whose stencil radius was enlarged after it was built, through its configuration, finds
    // the farther ranks that the larger ghost reach brings in. On a uniform level-5 mesh the reach
    // goes from 6 cells (radius 1) to 12 cells (radius 4): with more than two ranks, the rows two ranks
    // apart become neighbours.
    TEST_F(neighbourhood_exchanges, a_mesh_whose_stencil_radius_was_enlarged_afterwards_finds_the_farther_ranks)
    {
        constexpr std::size_t level = 5;
        constexpr int radius        = 4;
        auto config                 = mesh_config<dim>().min_level(level).max_level(level).disable_args_parse();
        auto mesh                   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        mesh.cfg().max_stencil_radius(radius);
        mesh = {mesh[mesh_id_t::cells], mesh};

        auto wide_config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(radius).disable_args_parse();
        auto wide_mesh   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), wide_config);
        EXPECT_TRUE_ALL_RANKS(neighbourhood_summary(mesh) == neighbourhood_summary(wide_mesh));
    }

    // The neighbours are the ranks whose subdomain is closer than the largest of the two ghost reaches.
    // With levels far apart the reach, counted in cells of the coarsest level of a rank, is many cells
    // of the max level, and the neighbourhood is found on the subdomains seen at a coarser level.
    //
    // The mesh is at the max level along a vertical band and coarsens away from it down to the min
    // level, so that every rank owns coarse cells. The first rank holds the rows at the bottom and the
    // last one the right half of the rows at the top, too far apart to be neighbours. In the band their
    // boundaries are not aligned with the coarse cells, and rounding them outwards is not enough to
    // bring the two ranks within the reach. The first rank also holds a strip along the left side, far from the last rank,
    // which brings the boxes of the two ranks within the reach: the decision is left to the subdomains.
    TEST_F(neighbourhood_exchanges, neighbours_are_the_ranks_within_the_ghost_reach_when_the_levels_are_far_apart)
    {
        constexpr int bottom_end = 97;  // the first rank holds the rows below
        constexpr int strip_end  = 200; // and the first coarse column up to this row
        constexpr int top_begin  = 322; // the last rank holds the rows from this one on
        constexpr int middle     = 1 << (far_max_level - 1);

        static_assert(top_begin - bottom_end > coarse_reach + largest_excess, "the first and the last ranks are not neighbours");
        static_assert(top_begin - strip_end < coarse_reach, "their boxes are within the reach");
        static_assert(middle - max_cells_per_coarse_cell > coarse_reach + largest_excess, "the strip is beyond the reach of the last rank");

        const auto level_of = [](int column)
        {
            const int from_band = column < coarse_columns / 2 ? coarse_columns / 2 - 1 - column : column - coarse_columns / 2;
            return far_max_level - static_cast<std::size_t>(std::min(from_band, static_cast<int>(far_max_level - far_min_level)));
        };
        auto mesh = mesh_with_levels_by_column(far_min_level, far_max_level, false, level_of);
        distribute(mesh,
                   [](const auto& cell, int size)
                   {
                       const double x   = fine_center(cell, 0);
                       const double row = fine_center(cell, 1);
                       if (row < bottom_end || (x < max_cells_per_coarse_cell && row < strip_end))
                       {
                           return 0;
                       }
                       if ((row > top_begin && x > middle) || size == 2)
                       {
                           return size - 1;
                       }
                       // the ranks in between share the rest, in columns
                       return 1 + static_cast<int>(cell.center(0) * (size - 2));
                   });

        EXPECT_TRUE_ALL_RANKS(mesh.ghost_physical_reach() == coarse_reach * mesh.cell_length(far_max_level));
        expect_neighbours_are_the_ranks_within_reach(mesh);
        if (mpi::communicator().size() >= 3)
        {
            EXPECT_FALSE(first_and_last_ranks_are_neighbours(mesh));
        }
    }

    // Two ranks compare their subdomains with the largest of their two reaches, so that they take the
    // same decision. The first rank owns coarse cells only and the last one fine cells only, with the
    // columns of the levels in between separating them: the last rank is within the reach of the first,
    // but the first is far beyond the own reach of the last.
    TEST_F(neighbourhood_exchanges, ranks_with_different_ghost_reaches_agree_on_being_neighbours)
    {
        constexpr int coarse_end = 20; // the columns below are at the min level
        constexpr int fine_begin = 26; // the columns from this one on are at the max level
        constexpr int fine_reach = coarse_reach / max_cells_per_coarse_cell;
        constexpr int gap        = (fine_begin - coarse_end) * max_cells_per_coarse_cell;
        static_assert(fine_reach < gap && gap < coarse_reach);

        const auto level_of = [](int column)
        {
            // two columns for each level in between
            const int level = static_cast<int>(far_min_level) + (column < coarse_end ? 0 : 1 + (column - coarse_end) / 2);
            return std::min(static_cast<std::size_t>(level), far_max_level);
        };
        auto mesh = mesh_with_levels_by_column(far_min_level, far_max_level, false, level_of);
        distribute(mesh,
                   [](const auto& cell, int size)
                   {
                       const double x = fine_center(cell, 0);
                       if (x < coarse_end * max_cells_per_coarse_cell)
                       {
                           return 0;
                       }
                       if (x > fine_begin * max_cells_per_coarse_cell || size == 2)
                       {
                           return size - 1;
                       }
                       // the ranks in between share the columns in between, in rows
                       return 1 + static_cast<int>(cell.center(1) * (size - 2));
                   });

        mpi::communicator world;
        const double dx = mesh.cell_length(far_max_level);
        if (world.size() >= 3)
        {
            EXPECT_TRUE_ALL_RANKS(world.rank() != 0 || mesh.ghost_physical_reach() == coarse_reach * dx);
            EXPECT_TRUE_ALL_RANKS(world.rank() != world.size() - 1 || mesh.ghost_physical_reach() == fine_reach * dx);
        }
        expect_neighbours_are_the_ranks_within_reach(mesh);
        EXPECT_TRUE(first_and_last_ranks_are_neighbours(mesh));
    }

    // On a periodic domain, the images are translated by the extent of the domain counted at the level
    // where the subdomains are compared, here coarser than the max level. The first and the last ranks
    // hold a few columns each, beyond the reach of each other directly and within it through the wrap.
    TEST_F(neighbourhood_exchanges, neighbours_through_the_wrap_are_found_when_the_levels_are_far_apart)
    {
        constexpr int first_begin = 6;
        constexpr int first_end   = 9;
        constexpr int last_begin  = 24;
        constexpr int last_end    = 27;
        static_assert((last_begin - first_end) * max_cells_per_coarse_cell > coarse_reach + largest_excess, "too far apart directly");
        static_assert((first_begin + coarse_columns - last_end) * max_cells_per_coarse_cell < coarse_reach,
                      "within the reach through the wrap");

        auto mesh = mesh_with_levels_by_column(far_min_level,
                                               far_max_level,
                                               true,
                                               [](int)
                                               {
                                                   return far_min_level;
                                               });
        distribute(mesh,
                   [](const auto& cell, int size)
                   {
                       const int column = cell.indices[0];
                       if (column >= first_begin && column < first_end)
                       {
                           return 0;
                       }
                       if ((column >= last_begin && column < last_end) || size == 2)
                       {
                           return size - 1;
                       }
                       // the ranks in between share the other columns, in rows
                       return 1 + static_cast<int>(cell.center(1) * (size - 2));
                   });

        EXPECT_TRUE_ALL_RANKS(mesh.ghost_physical_reach() == coarse_reach * mesh.cell_length(far_max_level));
        expect_neighbours_are_the_ranks_within_reach(mesh);
        EXPECT_TRUE(first_and_last_ranks_are_neighbours(mesh));
    }

    // The same when the period is not a whole number of cells of the level where the subdomains are
    // compared: the domain ends with half a coarse column, and the columns next to the wrap are at the
    // level where the period is whole. The first and the last ranks are within the reach through the wrap
    // by less than this half column: they are missed when the period is rounded up.
    TEST_F(neighbourhood_exchanges, neighbours_through_the_wrap_are_found_when_the_period_is_not_a_whole_number_of_coarse_cells)
    {
        constexpr int first_begin = 6;
        constexpr int first_end   = 9;
        constexpr int last_begin  = 24;
        constexpr int last_end    = 27;
        constexpr int half_column = max_cells_per_coarse_cell / 2;
        constexpr int period      = coarse_columns * max_cells_per_coarse_cell + half_column;
        constexpr int gap         = period - (last_end - first_begin) * max_cells_per_coarse_cell;
        static_assert((last_begin - first_end) * max_cells_per_coarse_cell > coarse_reach + largest_excess, "too far apart directly");
        static_assert(gap < coarse_reach && gap + half_column >= coarse_reach, "within the reach by less than half a coarse column");

        // each rank builds some of the rows
        mpi::communicator world;
        cl_t cells;
        for (int row = 0; row < 2 * coarse_columns; ++row)
        {
            if (row / 2 * world.size() / coarse_columns == world.rank())
            {
                cells[far_min_level + 1][{row}].add_interval({0, 4});
                cells[far_min_level + 1][{row}].add_interval({2 * coarse_columns - 4, 2 * coarse_columns + 1});
                if (row % 2 == 0)
                {
                    cells[far_min_level][{row / 2}].add_interval({2, coarse_columns - 2});
                }
            }
        }
        auto config = mesh_config<dim>().min_level(far_min_level).max_level(far_max_level).periodic(true).disable_args_parse();
        auto mesh   = mra::make_mesh(cells, config);
        ASSERT_EQ(mesh.domain_max_indices()[0] - mesh.domain_min_indices()[0], period);
        distribute(mesh,
                   [](const auto& cell, int size)
                   {
                       const double x = fine_center(cell, 0);
                       if (x > first_begin * max_cells_per_coarse_cell && x < first_end * max_cells_per_coarse_cell)
                       {
                           return 0;
                       }
                       if ((x > last_begin * max_cells_per_coarse_cell && x < last_end * max_cells_per_coarse_cell) || size == 2)
                       {
                           return size - 1;
                       }
                       // the ranks in between share the other columns, in rows
                       return 1 + static_cast<int>(cell.center(1) * (size - 2));
                   });

        EXPECT_TRUE_ALL_RANKS(mesh.ghost_physical_reach() == coarse_reach * mesh.cell_length(far_max_level));
        expect_neighbours_are_the_ranks_within_reach(mesh);
        EXPECT_TRUE(first_and_last_ranks_are_neighbours(mesh));
    }

    // The ghost reach is a bound worked out by hand from the construction of the ghosts: a wider
    // construction that does not update it would miss neighbours, and the tests above, which read the
    // reach, would not see it. Here the ghosts are built again with every rank as a neighbour: nothing
    // changes, and the ranks that are not in the neighbourhood have nothing to exchange.
    //
    // The first and the last ranks hold a strip of one coarse cell each, separated by a strip of the
    // other ranks whose thickness goes from one coarse cell to more than the reach. Every level is on each side.
    TEST_F(neighbourhood_exchanges, a_rank_outside_the_neighbourhood_contributes_to_no_ghost)
    {
        constexpr std::size_t min_level = 5;
        constexpr std::size_t max_level = 7;
        constexpr int cells_per_coarse  = 1 << (max_level - min_level);
        constexpr int held              = cells_per_coarse; // rows of the first and of the last rank
        constexpr int max_gap           = 16;               // in coarse cells

        mpi::communicator world;
        for (const bool periodic : {false, true})
        {
            for (const int radius : {1, 2, 3})
            {
                bool is_outside = false; // the first and the last ranks are not always neighbours
                for (int gap = 1; gap <= max_gap; ++gap)
                {
                    SCOPED_TRACE("periodic " + std::to_string(periodic) + ", radius " + std::to_string(radius) + ", gap "
                                 + std::to_string(gap));
                    // the rows of the last rank, which are not aligned with the coarse cells
                    const int last_begin = held + gap * cells_per_coarse + 1;

                    auto mesh = mesh_with_levels_by_column(min_level,
                                                           max_level,
                                                           periodic,
                                                           [&](int column)
                                                           {
                                                               return std::min(min_level + static_cast<std::size_t>(column) / 10, max_level);
                                                           });
                    distribute(mesh,
                               [&](const auto& cell, int size)
                               {
                                   const double row = cell.center(1) * (1 << max_level);
                                   if (row < held)
                                   {
                                       return 0;
                                   }
                                   if ((row > last_begin && row < last_begin + held) || size == 2)
                                   {
                                       return size - 1;
                                   }
                                   // the ranks in between share the other rows, in columns
                                   return 1 + static_cast<int>(cell.center(0) * (size - 2));
                               });
                    mesh.cfg().max_stencil_radius(radius);
                    mesh = {mesh[mesh_id_t::cells], mesh};

                    const auto with_every_rank = mesh_with_every_rank_as_neighbour(mesh);
                    ASSERT_EQ(neighbour_ranks(with_every_rank).size(), static_cast<std::size_t>(world.size() - 1));

                    EXPECT_TRUE_ALL_RANKS(same_cells_at_every_level(mesh, with_every_rank));
                    const auto neighbours = neighbour_ranks(mesh);
                    bool exchanges        = false;
                    for (int rank = 0; rank < world.size(); ++rank)
                    {
                        if (rank != world.rank() && !std::binary_search(neighbours.begin(), neighbours.end(), rank))
                        {
                            exchanges = exchanges || nb_cells_exchanged_with(with_every_rank, rank) != 0;
                        }
                    }
                    EXPECT_TRUE_ALL_RANKS(!exchanges);
                    is_outside = is_outside || !first_and_last_ranks_are_neighbours(mesh);
                }
                EXPECT_TRUE(is_outside || world.size() < 3);
            }
        }
    }

    // The boxes, the plan and what the rank holds of its neighbours follow the mesh through a swap
    TEST_F(neighbourhood_exchanges, boxes_and_plan_follow_the_swap)
    {
        auto a                 = make_mesh(3, 5);
        const auto boxes_of_a  = a.subdomain_boxes();
        const auto plan_of_a   = a.exchange_plan();
        const auto count_of_a  = a.mpi_neighbourhood().size();
        auto other             = refined_mesh();
        const auto boxes_other = other.subdomain_boxes();
        const auto plan_other  = other.exchange_plan();

        a.swap(other);
        EXPECT_EQ(other.mpi_neighbourhood().size(), count_of_a);
        ASSERT_EQ(a.subdomain_boxes().size(), boxes_of_a.size());
        for (std::size_t level = 0; level < boxes_of_a.size(); ++level)
        {
            EXPECT_EQ(a.subdomain_boxes()[level].lo, boxes_other[level].lo);
            EXPECT_EQ(a.subdomain_boxes()[level].hi, boxes_other[level].hi);
            EXPECT_EQ(other.subdomain_boxes()[level].lo, boxes_of_a[level].lo);
            EXPECT_EQ(other.subdomain_boxes()[level].hi, boxes_of_a[level].hi);
        }
        EXPECT_TRUE(a.exchange_plan() == plan_other);
        EXPECT_TRUE(other.exchange_plan() == plan_of_a);
    }

    // A mesh adapted from a reference mesh whose subdomains did not change keeps its neighbourhood,
    // and gets the plan of a mesh built from scratch
    TEST_F(neighbourhood_exchanges, neighbourhood_kept_when_the_subdomains_do_not_change)
    {
        auto config      = mesh_config<dim>().min_level(3).max_level(5).disable_args_parse();
        auto ref         = make_mesh(3, 5);
        const auto cells = ref[mesh_id_t::cells];

        const mesh_t kept(cells, ref);
        const auto fresh = mra::make_mesh(cells, config);

        EXPECT_EQ(neighbourhood_summary(kept), neighbourhood_summary(ref));
        EXPECT_EQ(neighbourhood_summary(kept), neighbourhood_summary(fresh));
        EXPECT_TRUE(kept == ref);
        EXPECT_TRUE(kept.exchange_plan() == fresh.exchange_plan());
    }

    // Cells that moved to another rank: the neighbourhood is found again, as a mesh built from them would
    TEST_F(neighbourhood_exchanges, neighbourhood_found_again_when_a_subdomain_changes)
    {
        mpi::communicator world;
        auto config = mesh_config<dim>().min_level(3).max_level(5).disable_args_parse();
        auto ref    = make_mesh(3, 5);

        // every rank takes the cells of the next one
        ca_t moved;
        const auto next   = (world.rank() + 1) % world.size();
        const auto prev   = (world.rank() + world.size() - 1) % world.size();
        mpi::request send = world.isend(prev, 0, ref[mesh_id_t::cells]);
        world.recv(next, 0, moved);
        send.wait();

        const mesh_t rediscovered(moved, ref);
        const auto fresh = mra::make_mesh(moved, config);

        EXPECT_EQ(neighbourhood_summary(rediscovered), neighbourhood_summary(fresh));
        EXPECT_TRUE(rediscovered == fresh);
        EXPECT_TRUE(rediscovered.exchange_plan() == fresh.exchange_plan());
    }

    namespace
    {
        // The cells of a mesh with those of its first rows of each level refined
        ca_t first_rows_refined(const mesh_t& mesh)
        {
            cl_t cl;
            for_each_interval(mesh[mesh_id_t::cells],
                              [&](std::size_t level, const auto& i, const auto& index)
                              {
                                  if (level < mesh.max_level() && index[0] < mesh[mesh_id_t::cells][level].min_indices()[1] + 2)
                                  {
                                      cl[level + 1][2 * index[0]].add_interval(i << 1);
                                      cl[level + 1][(2 * index[0]) + 1].add_interval(i << 1);
                                  }
                                  else
                                  {
                                      cl[level][index[0]].add_interval(i);
                                  }
                              });
            return {cl, false};
        }
    }

    // Cells refined inside the subdomain of each rank cover the region they covered: the mesh built
    // from them keeps the subdomain of the reference, which is that of a mesh built from scratch
    TEST_F(neighbourhood_exchanges, subdomain_kept_when_the_cells_cover_the_same_region)
    {
        auto config = mesh_config<dim>().min_level(3).max_level(6).disable_args_parse();
        auto ref    = mra::make_mesh(make_mesh(3, 5)[mesh_id_t::cells], config);

        const auto refined = first_rows_refined(ref);
        ASSERT_FALSE(refined == ref[mesh_id_t::cells]);

        const mesh_t adapted(refined, ref);
        const auto fresh = mra::make_mesh(refined, config);

        EXPECT_TRUE_ALL_RANKS(same_subdomain(adapted, ref));
        EXPECT_TRUE_ALL_RANKS(same_subdomain(adapted, fresh));
        EXPECT_EQ(neighbourhood_summary(adapted), neighbourhood_summary(fresh));
    }

    // Rank 0 gives its last cell to rank 1 while the other ranks refine theirs: the subdomains of the
    // two ranks are built again from their cells, and those of the others are kept
    TEST_F(neighbourhood_exchanges, subdomain_built_again_when_a_cell_moves_to_another_rank)
    {
        mpi::communicator world;
        if (world.size() < 2)
        {
            GTEST_SKIP() << "needs two ranks";
        }
        auto config = mesh_config<dim>().min_level(3).max_level(6).disable_args_parse();
        auto ref    = mra::make_mesh(make_mesh(3, 5)[mesh_id_t::cells], config);

        ca_t cells = world.rank() > 1 ? first_rows_refined(ref) : ref[mesh_id_t::cells];

        // the last cell of rank 0, at level 5: x and y
        std::vector<int> given(2);
        if (world.rank() == 0)
        {
            for_each_interval(cells[5],
                              [&](std::size_t, const auto& i, const auto& index)
                              {
                                  given = {i.end - 1, static_cast<int>(index[0])};
                              });
            cl_t moved_cl;
            moved_cl[5][given[1]].add_interval({given[0], given[0] + 1});
            const ca_t moved{moved_cl, false};
            cl_t kept;
            difference(cells[5], moved[5])(
                [&](const auto& i, const auto& index)
                {
                    kept[5][index[0]].add_interval(i);
                });
            cells = {kept, false};
            world.send(1, 0, given);
        }
        else if (world.rank() == 1)
        {
            world.recv(0, 0, given);
            cl_t extended;
            for_each_interval(cells,
                              [&](std::size_t level, const auto& i, const auto& index)
                              {
                                  extended[level][index[0]].add_interval(i);
                              });
            extended[5][given[1]].add_interval({given[0], given[0] + 1});
            cells = {extended, false};
        }

        const mesh_t adapted(cells, ref);
        const auto fresh = mra::make_mesh(cells, config);

        EXPECT_TRUE_ALL_RANKS(same_subdomain(adapted, fresh));
        EXPECT_TRUE_ALL_RANKS(world.rank() <= 1 ? !same_subdomain(adapted, ref) : same_subdomain(adapted, ref));
        EXPECT_EQ(neighbourhood_summary(adapted), neighbourhood_summary(fresh));
    }

    // A rank holds, of the mesh of a neighbour, the cells within the margin of its own subdomain, at
    // the levels where the subdomains are less than twice the margin apart.
    TEST_F(neighbourhood_exchanges, a_neighbour_is_known_by_the_cells_near_this_rank)
    {
        mpi::communicator world;

        // wide enough for a rank to hold cells further than the margin from its neighbour
        auto mesh = make_mesh(3, 8);
        ASSERT_TRUE(mesh.neighbourhood_scope().is_restricted());
        EXPECT_TRUE_ALL_RANKS(mesh.mpi_neighbourhood().empty() || mesh.neighbour_meshes_extent() == NeighbourMeshExtent::halo);

        std::array<std::vector<ca_t>, 3> everyone;
        const std::array ids{mesh_id_t::cells, mesh_id_t::cells_and_ghosts, mesh_id_t::reference};
        for (std::size_t k = 0; k < ids.size(); ++k)
        {
            mpi::all_gather(world, mesh[ids[k]], everyone[k]);
        }

        bool cut_something      = false;
        const auto expect_halos = [&]()
        {
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                // what the neighbour sent, decided from its own scope
                const auto theirs_scope = mesh.neighbourhood_scope().of_neighbour(neighbour.boxes);
                for (std::size_t k = 0; k < ids.size(); ++k)
                {
                    const auto& theirs = everyone[k][static_cast<std::size_t>(neighbour.rank)];
                    for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                    {
                        mesh_t::lca_type sent(level);
                        if (!theirs[level].empty() && theirs_scope.shares_cells_with(mesh.subdomain_boxes(), level))
                        {
                            sent = theirs_scope.cut_for(theirs[level], mesh.subdomain_boxes(), level);
                        }
                        EXPECT_TRUE(same_cells(neighbour.mesh[ids[k]][level], sent)) << "level " << level << " of array " << k;
                        cut_something = cut_something || sent.nb_cells() < theirs[level].nb_cells();
                    }
                }
            }
        };
        expect_halos();
        // the test is not empty: some rank cut something
        EXPECT_TRUE(mpi::all_reduce(world, cut_something, std::logical_or<bool>()));

        // all that a rank holds of each neighbour, to compare after the full meshes and back
        struct held_of_a_neighbour
        {
            std::vector<ca_t> arrays;
            ca_t union_cells, domain, subdomain;
        };

        const auto held = [&]()
        {
            std::vector<held_of_a_neighbour> all;
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                held_of_a_neighbour h{{}, neighbour.mesh.get_union(), neighbour.mesh.domain_pyramid(), {}};
                for (std::size_t id = 0; id < static_cast<std::size_t>(mesh_id_t::count); ++id)
                {
                    h.arrays.push_back(neighbour.mesh[static_cast<mesh_id_t>(id)]);
                }
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    h.subdomain[level] = neighbour.mesh.subdomain(level);
                }
                all.push_back(std::move(h));
            }
            return all;
        };
        const auto same_held = [&](const std::vector<held_of_a_neighbour>& a, const std::vector<held_of_a_neighbour>& b)
        {
            bool same = a.size() == b.size();
            for (std::size_t k = 0; same && k < a.size(); ++k)
            {
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    for (std::size_t id = 0; id < a[k].arrays.size(); ++id)
                    {
                        same = same && same_cells(a[k].arrays[id][level], b[k].arrays[id][level]);
                    }
                    same = same && same_cells(a[k].union_cells[level], b[k].union_cells[level])
                        && same_cells(a[k].domain[level], b[k].domain[level]) && same_cells(a[k].subdomain[level], b[k].subdomain[level]);
                }
            }
            return same;
        };
        const auto as_built = held();
        bool union_received = false;

        // the full meshes on request
        mesh.ensure_full_neighbour_meshes();
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            union_received = union_received || neighbour.mesh.get_union().nb_cells() > 0;
        }
        EXPECT_EQ(mesh.neighbour_meshes_extent(), NeighbourMeshExtent::full);
        for (const auto& neighbour : mesh.mpi_neighbourhood())
        {
            for (std::size_t k = 0; k < ids.size(); ++k)
            {
                const auto& theirs = everyone[k][static_cast<std::size_t>(neighbour.rank)];
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    EXPECT_TRUE(same_cells(neighbour.mesh[ids[k]][level], theirs[level])) << "level " << level << " of array " << k;
                }
            }
        }

        // and back to the halos received with the mesh, without communication: the same cell arrays,
        // union, domain and subdomain as the construction left
        mesh.release_full_neighbour_meshes();
        EXPECT_TRUE_ALL_RANKS(mesh.mpi_neighbourhood().empty() || mesh.neighbour_meshes_extent() == NeighbourMeshExtent::halo);
        expect_halos();
        EXPECT_TRUE_ALL_RANKS(same_held(held(), as_built));
        // the test is not empty: the full meshes came with their union cells
        EXPECT_TRUE(mpi::all_reduce(world, union_received, std::logical_or<bool>()));
    }

    // The cell containers are plain values for boost: no class information, no tracking, and the intervals
    // leave in one block.
    static_assert(boost::serialization::tracking_level<Interval<int, long long>>::value == boost::serialization::track_never);
    static_assert(boost::serialization::tracking_level<LevelCellArray<2>>::value == boost::serialization::track_never);
    static_assert(boost::serialization::tracking_level<CellArray<2>>::value == boost::serialization::track_never);
    static_assert(boost::serialization::implementation_level<Interval<int, long long>>::value == boost::serialization::object_serializable);
    static_assert(boost::serialization::implementation_level<LevelCellArray<2>>::value == boost::serialization::object_serializable);
    static_assert(boost::serialization::implementation_level<CellArray<2>>::value == boost::serialization::object_serializable);
    static_assert(boost::mpi::is_mpi_datatype<Interval<int, long long>>::value);

    // A cell array that goes through a message comes back the same, down to the storage indices
    TEST_F(neighbourhood_exchanges, a_cell_array_survives_a_message)
    {
        mpi::communicator world;
        auto mesh = make_mesh(3, 6);

        ca_t received;
        mpi::request send = world.isend((world.rank() + 1) % world.size(), 0, mesh[mesh_id_t::reference]);
        world.recv((world.rank() + world.size() - 1) % world.size(), 0, received);
        send.wait();

        // the same cells as the mesh of the previous rank has, which is what it sent
        std::vector<ca_t> everyone;
        mpi::all_gather(world, mesh[mesh_id_t::reference], everyone);
        const auto& expected = everyone[static_cast<std::size_t>((world.rank() + world.size() - 1) % world.size())];
        for (std::size_t level = 0; level <= ca_t::max_size; ++level)
        {
            ASSERT_TRUE(received[level] == expected[level]) << "level " << level;
            for_each_interval(received[level],
                              [&](std::size_t, const auto& interval, const auto& index)
                              {
                                  EXPECT_EQ(interval.index, expected[level].get_interval(interval, index).index);
                              });
        }
    }

    // The graduation that exchanges with the neighbours the cells near them only gives the cells of the
    // graduation that exchanges all of them: here a cascade crosses the boundary between two subdomains.
    TEST_F(neighbourhood_exchanges, graduation_restricted_to_the_neighbourhood_is_the_same)
    {
        mpi::communicator world;

        // cells of level 5, the first row of each subdomain and the last one refined down to level 8
        auto base            = make_mesh(5, 5);
        const auto first_row = base.subdomain(5).min_indices()[1];
        const auto last_row  = base.subdomain(5).max_indices()[1] - 1;
        mesh_t::cl_type cl;
        for_each_cell(base[mesh_id_t::cells],
                      [&](const auto& cell)
                      {
                          const int x = cell.indices[0];
                          const int y = cell.indices[1];
                          if ((y == first_row || y == last_row) && x >= 12 && x < 20)
                          {
                              for (int fine_y = 8 * y; fine_y < 8 * (y + 1); ++fine_y)
                              {
                                  cl[8][{fine_y}].add_interval({8 * x, 8 * (x + 1)});
                              }
                          }
                          else
                          {
                              cl[5][{y}].add_interval({x, x + 1});
                          }
                      });
        auto config     = mesh_config<dim>().min_level(5).max_level(8).disable_args_parse();
        const auto mesh = mra::make_mesh(cl, config);

        // radius 2 takes the exchange of the boundary contiguity that gives the neighbours' cells from their F
        for (const auto [width, radius] : {
                 std::pair{1U, 1},
                 std::pair{2U, 1},
                 std::pair{1U, 2},
                 std::pair{2U, 2}
        })
        {
            ca_t everything = mesh[mesh_id_t::cells];
            ca_t restricted = mesh[mesh_id_t::cells];
            make_graduation(everything, mesh.domain_pyramid(), mesh.mpi_neighbourhood(), mesh.periodicity(), width, radius);
            const auto scope = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), 2 * (static_cast<long long>(width) + 1));
            make_graduation(restricted, mesh.domain_pyramid(), mesh.mpi_neighbourhood(), mesh.periodicity(), width, radius, scope);

            bool same = true;
            for (std::size_t level = 0; level <= ca_t::max_size; ++level)
            {
                same = same && same_cells(everything[level], restricted[level]);
            }
            SCOPED_TRACE("graduation width " + std::to_string(width) + ", radius " + std::to_string(radius));
            EXPECT_TRUE_ALL_RANKS(same);
            // the cascade did cross a boundary: some cells were added
            EXPECT_TRUE(mpi::all_reduce(world, everything.nb_cells() > mesh[mesh_id_t::cells].nb_cells(), std::logical_or<bool>()));
        }
    }

    // A margin that does not cover the grading of a cell is refused, on every rank, before any exchange
    TEST_F(neighbourhood_exchanges, graduation_refuses_a_margin_too_small)
    {
        const auto mesh  = make_mesh(3, 5);
        ca_t cells       = mesh[mesh_id_t::cells];
        const auto scope = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), 3);
        EXPECT_THROW(make_graduation(cells, mesh.domain_pyramid(), mesh.mpi_neighbourhood(), mesh.periodicity(), 1, 1, scope),
                     std::invalid_argument);
    }

    namespace
    {
        // The plan reads the cells of the neighbours within the margin only: the full meshes give the
        // same plan, and receiving them does not change the plan of the mesh. Returns whether the plan
        // exchanges periodic ghosts somewhere.
        template <class Mesh>
        bool expect_the_plan_independent_of_the_extent_of_the_neighbour_meshes(Mesh& mesh)
        {
            mpi::communicator world;
            const auto from_halos = mesh.exchange_plan();
            EXPECT_TRUE_ALL_RANKS(make_exchange_plan(mesh, mesh.neighbourhood_scope()) == from_halos);

            mesh.ensure_full_neighbour_meshes();
            EXPECT_TRUE(mesh.exchange_plan() == from_halos);
            EXPECT_TRUE_ALL_RANKS(make_exchange_plan(mesh, mesh.neighbourhood_scope()) == from_halos);
            // and the full scope on the full meshes too
            EXPECT_TRUE_ALL_RANKS(make_exchange_plan(mesh, NeighbourhoodScope<Mesh::dim>::full()) == from_halos);

            bool periodic_cells = false;
            for (std::size_t level = 0; level <= mesh.max_level(); ++level)
            {
                for (const auto& exchange : from_halos.at(level))
                {
                    periodic_cells = periodic_cells || exchange.has_periodic_cells();
                }
            }
            return mpi::all_reduce(world, periodic_cells, std::logical_or<bool>());
        }
    }

    TEST_F(neighbourhood_exchanges, the_plan_does_not_depend_on_the_extent_of_the_neighbour_meshes)
    {
        auto mesh = refined_mesh();
        EXPECT_FALSE(expect_the_plan_independent_of_the_extent_of_the_neighbour_meshes(mesh));
    }

    // The same for periodic meshes: the cells near the periodic images of a subdomain are those that the
    // periodic ghosts read
    TEST_F(neighbourhood_exchanges, the_periodic_plan_does_not_depend_on_the_extent_of_the_neighbour_meshes)
    {
        auto mesh = periodic_adapted_mesh<2>(2, 7);
        ASSERT_TRUE(mesh.neighbourhood_scope().is_restricted());
        const auto held = [&]()
        {
            std::size_t cells = 0;
            for (const auto& neighbour : mesh.mpi_neighbourhood())
            {
                cells += neighbour.mesh[mesh_id_t::reference].nb_cells();
            }
            return cells;
        };
        const std::size_t halos = held();
        // the test is not empty: some periodic ghost is exchanged, and some halo was cut
        EXPECT_TRUE(expect_the_plan_independent_of_the_extent_of_the_neighbour_meshes(mesh));
        mpi::communicator world;
        EXPECT_TRUE(mpi::all_reduce(world, held() > halos, std::logical_or<bool>()));
    }

    TEST_F(neighbourhood_exchanges, the_periodic_plan_in_3d_does_not_depend_on_the_extent_of_the_neighbour_meshes)
    {
        auto mesh = periodic_adapted_mesh<3>(2, 5);
        ASSERT_TRUE(mesh.neighbourhood_scope().is_restricted());
        EXPECT_TRUE(expect_the_plan_independent_of_the_extent_of_the_neighbour_meshes(mesh));
    }

    // What a rank holds in its cache never decides who exchanges with whom: a rank that drops its tables
    // alone takes part in the next update as the others do.
    TEST_F(neighbourhood_exchanges, one_rank_that_drops_its_tables_still_exchanges)
    {
        mpi::communicator world;
        fields_on_a_mesh<double> dropped(refined_mesh());
        fields_on_a_mesh<double> kept(refined_mesh());
        update_ghost_mr(dropped.u, dropped.v);
        update_ghost_mr(kept.u, kept.v);

        if (world.rank() == 0)
        {
            dropped.mesh.clear_entry_tables();
        }
        dropped.u.fill(0);
        kept.u.fill(0);
        for_each_cell(dropped.mesh[mesh_id_t::cells],
                      [&](const auto& cell)
                      {
                          dropped.u[cell] = 2. * cell_value(cell);
                          kept.u[cell]    = 2. * cell_value(cell);
                      });
        update_ghost_mr(dropped.u, dropped.v);
        update_ghost_mr(kept.u, kept.v);
        EXPECT_TRUE_ALL_RANKS(close(reference_values(dropped.u), reference_values(kept.u), 0.));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(dropped.v), reference_values(kept.v), 0.));
    }

    namespace
    {
        // How many times the set function below was called.
        std::size_t n_builds = 0;

        auto counted_cells = stencil_table(
            [](const auto& m, std::size_t level)
            {
                using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                ++n_builds;
                return self(m[m_id_t::cells][level]);
        },
            Stencil<1, 2>{{0, 0}});
    }

    // Receiving the meshes of the neighbours again does not change the cells of the mesh: its tables stay,
    // those of the boundary conditions as any other.
    TEST_F(neighbourhood_exchanges, neighbour_updates_keep_the_tables_of_the_mesh)
    {
        fields_on_a_mesh<double> f(refined_mesh());
        update_ghost_mr(f.u, f.v); // records the tables of the ghost update and of the boundary conditions
        const auto level = f.mesh.max_level();
        n_builds         = 0;
        for_each_entry(f.mesh, counted_cells(level), [](const auto&) {});
        ASSERT_EQ(n_builds, 1u);

        const auto before = reference_values(f.u);
        f.mesh.update_neighbour_subdomain();
        f.mesh.update_meshid_neighbour(mesh_id_t::cells);
        f.mesh.ensure_full_neighbour_meshes();
        f.mesh.update_mesh_neighbour();
        for_each_entry(f.mesh, counted_cells(level), [](const auto&) {});
        EXPECT_TRUE_ALL_RANKS(n_builds == 1u);

        // the ghost update reads the same tables and gives the same values
        update_ghost_mr(f.u, f.v);
        EXPECT_TRUE_ALL_RANKS(close(reference_values(f.u), before, 0.));
    }

    // The exchanges follow the plan whatever the value type of the fields and whether the tables are on
    TEST_F(neighbourhood_exchanges, ghosts_of_every_value_type_and_without_tables)
    {
        fields_on_a_mesh<double> with_tables(refined_mesh());
        fields_on_a_mesh<double> without_tables(refined_mesh());
        fields_on_a_mesh<float> in_float(refined_mesh());

        update_ghost_mr(with_tables.u, with_tables.v);
        update_ghost_mr(in_float.u, in_float.v);
        set_entry_tables_enabled(false);
        update_ghost_mr(without_tables.u, without_tables.v);
        set_entry_tables_enabled(true);

        EXPECT_TRUE_ALL_RANKS(close(reference_values(without_tables.u), reference_values(with_tables.u), 0.));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(without_tables.v), reference_values(with_tables.v), 0.));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(in_float.u), reference_values(with_tables.u), 1e-6));
        EXPECT_TRUE_ALL_RANKS(close(reference_values(in_float.v), reference_values(with_tables.v), 1e-6));
    }

    // Same for the tags of the interface, assigned or merged
    TEST_F(neighbourhood_exchanges, tags_of_every_value_type)
    {
        for (const bool erase : {false, true})
        {
            tags_on_a_mesh<std::uint8_t> bytes(refined_mesh());
            tags_on_a_mesh<int> ints(refined_mesh());
            const auto before = reference_values(bytes.tag);
            for (std::size_t level = 1; level <= bytes.mesh.max_level(); ++level)
            {
                update_tag_subdomains(level, bytes.tag, erase);
                update_tag_subdomains(level, ints.tag, erase);
            }
            SCOPED_TRACE(erase ? "erase" : "merge");
            EXPECT_TRUE_ALL_RANKS(reference_values(bytes.tag) == reference_values(ints.tag));
            // something came from a neighbour
            mpi::communicator world;
            EXPECT_TRUE(mpi::all_reduce(world, reference_values(bytes.tag) != before, std::logical_or<bool>()));
        }
    }

    // Copies of the neighbours cut too close to the subdomains (a margin that does not cover the mesh):
    // the ranks find out when they check their plans, which gives the message the construction of a
    // mesh aborts with, in place of a wrong exchange or a wait for a message that does not come.
    TEST_F(neighbourhood_exchanges, a_margin_that_does_not_cover_the_mesh_is_found_out)
    {
        mpi::communicator world;
        auto mesh        = refined_mesh();
        const auto scope = mesh.neighbourhood_scope();
        EXPECT_TRUE_ALL_RANKS(detail::check_exchange_plan(mesh.exchange_plan(), mesh, scope).empty());

        const auto tiny = NeighbourhoodScope<dim>::restricted(mesh.subdomain_boxes(), 1);
        for (auto& neighbour : mesh.mpi_neighbourhood())
        {
            auto& reference = neighbour.mesh[mesh_id_t::reference];
            for (std::size_t level = 0; level <= ca_t::max_size; ++level)
            {
                reference[level] = tiny.cut_for(reference[level], mesh.subdomain_boxes(), level);
            }
        }
        const auto disagreement = detail::check_exchange_plan(make_exchange_plan(mesh, scope), mesh, scope);
        if (!disagreement.empty())
        {
            EXPECT_NE(disagreement.find("does not cover this mesh"), std::string::npos) << disagreement;
        }
        EXPECT_TRUE(mpi::all_reduce(world, !disagreement.empty(), std::logical_or<bool>()));
    }

    namespace
    {
        // The cells and the values of a field on every rank, gathered on rank 0: (level, i, j) -> value
        template <class Field>
        std::map<std::array<int, 3>, double> global_state(const Field& u)
        {
            mpi::communicator world;
            std::vector<double> local; // (level, i, j, value) for each cell
            for_each_cell(u.mesh()[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              local.insert(local.end(),
                                           {static_cast<double>(cell.level),
                                            static_cast<double>(cell.indices[0]),
                                            static_cast<double>(cell.indices[1]),
                                            u[cell]});
                          });
            std::vector<std::vector<double>> all;
            mpi::gather(world, local, all, 0);
            std::map<std::array<int, 3>, double> state;
            for (const auto& chunk : all)
            {
                for (std::size_t k = 0; k < chunk.size(); k += 4)
                {
                    state[{static_cast<int>(chunk[k]), static_cast<int>(chunk[k + 1]), static_cast<int>(chunk[k + 2])}] = chunk[k + 3];
                }
            }
            return state;
        }

        // An advected disk on an adapted mesh, load balanced by the adaptation every `load_balancing_at`
        // adaptations (0: never). After each step: the global state and the cells of this rank, and
        // whether the mesh and its neighbourhood are those of a mesh built from the same cells.
        struct advection_run
        {
            std::vector<std::map<std::array<int, 3>, double>> states;
            std::vector<ca_t> cells;
            bool neighbourhood_as_built          = true;
            bool restricted_after_load_balancing = true;
        };

        advection_run advect(std::uint32_t load_balancing_at, std::size_t steps)
        {
            const auto saved        = args::load_balancing_at;
            args::load_balancing_at = load_balancing_at;

            auto config = mesh_config<dim>().min_level(3).max_level(7).max_stencil_size(2).disable_args_parse();
            auto mesh   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
            auto u      = make_scalar_field<double>("u", mesh);
            u.fill(0.);
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              const auto c    = cell.center();
                              const double d2 = (c[0] - 0.3) * (c[0] - 0.3) + (c[1] - 0.3) * (c[1] - 0.3);
                              u[cell]         = d2 <= 0.04 ? 1. : 0.;
                          });
            make_bc<Dirichlet<1>>(u, 0.);

            const std::array<double, 2> a{1., 1.};
            const double dt = 0.5 * mesh.min_cell_length();
            auto unp1       = make_scalar_field<double>("unp1", mesh);
            auto adaptation = make_MRAdapt(u);
            auto cfg        = mra_config().epsilon(2e-4);

            advection_run run;
            for (std::size_t step = 0; step < steps; ++step)
            {
                adaptation(cfg); // load balances every load_balancing_at adaptations, after the adaptation
                update_ghost_mr(u);
                unp1.resize();
                unp1 = u - dt * upwind(a, u);
                std::swap(u.array(), unp1.array());

                run.states.push_back(global_state(u));
                const auto fresh           = mra::make_mesh(mesh[mesh_id_t::cells], config);
                run.neighbourhood_as_built = run.neighbourhood_as_built && neighbourhood_summary(mesh) == neighbourhood_summary(fresh)
                                          && mesh == fresh && same_subdomain(mesh, fresh) && mesh.exchange_plan() == fresh.exchange_plan();
                run.restricted_after_load_balancing = run.restricted_after_load_balancing && mesh.neighbourhood_scope().is_restricted()
                                                   && (mesh.mpi_neighbourhood().empty()
                                                       || mesh.neighbour_meshes_extent() == NeighbourMeshExtent::halo);
                run.cells.push_back(mesh[mesh_id_t::cells]);
            }
            args::load_balancing_at = saved;
            return run;
        }
    }

    // Load balancing requested by --load-balancing-at keeps the exchanges restricted to the neighbourhood:
    // after each migration the neighbourhood, the boxes, the halos and the plan are those of a mesh built
    // from the new cells, and the result is the one without load balancing.
    TEST_F(neighbourhood_exchanges, adaptation_with_load_balancing_keeps_restricted_exchanges)
    {
        mpi::communicator world;
        const std::size_t steps = 8;
        const auto reference    = advect(0, steps);
        const auto balanced     = advect(2, steps);

        EXPECT_TRUE_ALL_RANKS(reference.neighbourhood_as_built);
        EXPECT_TRUE_ALL_RANKS(balanced.neighbourhood_as_built);
        EXPECT_TRUE_ALL_RANKS(balanced.restricted_after_load_balancing);

        bool same = true;
        if (world.rank() == 0)
        {
            for (std::size_t step = 0; step < steps && same; ++step)
            {
                same = reference.states[step].size() == balanced.states[step].size();
                for (const auto& [key, value] : reference.states[step])
                {
                    const auto it = balanced.states[step].find(key);
                    if (it == balanced.states[step].end() || std::abs(it->second - value) > 1e-13)
                    {
                        same = false;
                        break;
                    }
                }
                if (!same)
                {
                    ADD_FAILURE() << "the run with load balancing differs from the run without at step " << step;
                }
            }
        }
        mpi::broadcast(world, same, 0);
        EXPECT_TRUE_ALL_RANKS(same);

        // the test is not empty: the load balancing moved cells from a rank to another, so that a rank owns
        // other cells than without load balancing
        bool moved = false;
        for (std::size_t step = 0; step < steps; ++step)
        {
            for (std::size_t level = 0; level <= ca_t::max_size; ++level)
            {
                moved = moved || !same_cells(reference.cells[step][level], balanced.cells[step][level]);
            }
        }
        EXPECT_TRUE(mpi::all_reduce(world, moved, std::logical_or<bool>()));
    }

    namespace
    {
        // Rank 0 owns a band of cells far from all the others, which share the rest of the domain: it has
        // no neighbour and holds its (empty) neighbourhood in full, while the others hold halos.
        mesh_t mesh_with_an_isolated_rank()
        {
            mpi::communicator world;
            constexpr int level = 5;
            mesh_t::cl_type cl;
            if (world.rank() == 0)
            {
                for (int y = 0; y < 32; ++y)
                {
                    cl[level][{y}].add_interval({0, 2});
                }
            }
            else
            {
                const int others = world.size() - 1;
                const int r      = world.rank() - 1;
                for (int y = 32 * r / others; y < 32 * (r + 1) / others; ++y)
                {
                    cl[level][{y}].add_interval({24, 32});
                }
            }
            return mra::make_mesh(cl, mesh_config<dim>().min_level(level).max_level(level).disable_args_parse());
        }
    }

    // The readers of the full neighbour meshes get them themselves: called directly, on a rank without
    // neighbour and on ranks that hold halos, they neither throw on some ranks nor leave the others
    // waiting in a collective.
    TEST_F(neighbourhood_exchanges, readers_of_full_meshes_get_them_on_every_rank)
    {
        namespace lb = samurai::load_balancing;
        mpi::communicator world;
        {
            auto mesh = mesh_with_an_isolated_rank();
            if (world.rank() == 0)
            {
                ASSERT_TRUE(mesh.mpi_neighbourhood().empty());
            }
            const auto graph = lb::build_cell_graph<int>(mesh, lb::weight::uniform());
            EXPECT_EQ(static_cast<std::size_t>(graph.vtxdist.back()), mpi::all_reduce(world, mesh.nb_cells(mesh_id_t::cells), std::plus<>()));
            EXPECT_EQ(mesh.neighbour_meshes_extent(), NeighbourMeshExtent::full);
        }
        {
            auto mesh  = mesh_with_an_isolated_rank();
            auto flags = lb::Diffusion{}.partition(mesh, lb::weight::uniform());
            EXPECT_EQ(flags.mesh().nb_cells(mesh_id_t::cells), mesh.nb_cells(mesh_id_t::cells));
        }
    }

    namespace
    {
        // A strategy written without the halos in mind: it records what it holds of its neighbours and
        // keeps every cell where it is, so that the load balancing moves nothing.
        struct strategy_that_reads_its_neighbours
        {
            NeighbourMeshExtent* seen;

            template <class Mesh, class Weight>
            auto partition(Mesh& mesh, const Weight&) const
            {
                *seen = mesh.neighbour_meshes_extent();
                mpi::communicator world;
                auto flags = make_scalar_field<int>("lb_flags", mesh);
                flags.fill(world.rank());
                return flags;
            }

            std::string name() const
            {
                return "reads-its-neighbours";
            }
        };

        // The same that says it partitions with the halos
        struct strategy_with_halos : strategy_that_reads_its_neighbours
        {
            static constexpr bool supports_neighbour_halos = true;
        };
    }

    // A strategy that does not say it works with the halos gets the full meshes of the neighbours, as before
    // them, and the mesh holds the halos again when no cell moved
    TEST_F(neighbourhood_exchanges, load_balancing_gives_full_meshes_unless_halos_are_supported)
    {
        namespace lb = samurai::load_balancing;
        fields_on_a_mesh<double> f(refined_mesh());
        const bool has_neighbours = !f.mesh.mpi_neighbourhood().empty();
        const auto plan           = f.mesh.exchange_plan();
        const auto before         = reference_values(f.u);

        auto seen     = NeighbourMeshExtent::halo;
        auto balancer = lb::make_load_balancer(lb::LoadBalanceConfig{}, strategy_that_reads_its_neighbours{&seen});
        balancer.load_balance(lb::weight::uniform(), f.u);
        EXPECT_EQ(seen, NeighbourMeshExtent::full);
        EXPECT_TRUE_ALL_RANKS(!has_neighbours || f.mesh.neighbour_meshes_extent() == NeighbourMeshExtent::halo);
        EXPECT_TRUE(f.mesh.exchange_plan() == plan);
        EXPECT_TRUE_ALL_RANKS(close(reference_values(f.u), before, 0.));

        seen            = NeighbourMeshExtent::full;
        auto with_halos = lb::make_load_balancer(lb::LoadBalanceConfig{}, strategy_with_halos{{&seen}});
        with_halos.load_balance(lb::weight::uniform(), f.u);
        EXPECT_TRUE_ALL_RANKS(!has_neighbours || seen == NeighbourMeshExtent::halo);

        // full meshes the caller asked for stay full
        f.mesh.ensure_full_neighbour_meshes();
        balancer.load_balance(lb::weight::uniform(), f.u);
        EXPECT_EQ(f.mesh.neighbour_meshes_extent(), NeighbourMeshExtent::full);
    }
}
