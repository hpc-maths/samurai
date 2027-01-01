// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The graduation of a mesh split between processes, on random refinements and coarsenings: the
// cells it gives on the subdomains, put together, are those of the graduation of the whole mesh on
// one process and, where no boundary contiguity applies, those of a plain fixed-point reference
// computed on the finest level.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <set>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/mpi/collectives.hpp>
#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/box.hpp>
#include <samurai/cell_array.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace mpi = boost::mpi;

namespace samurai
{
    namespace
    {
        constexpr std::size_t dim = 2;
        using ca_t                = CellArray<dim>;
        using cl_t                = CellList<dim>;

        class graduation_parallel : public samurai_test::MpiTest
        {
        };

        // How the domain is split between the processes
        enum class Decomposition
        {
            rows,    // one unit box per process, side by side along x
            columns, // one unit box per process, stacked along y
            samurai  // the unit box, split by samurai
        };

        std::string name(Decomposition d)
        {
            switch (d)
            {
                case Decomposition::rows:
                    return "rows";
                case Decomposition::columns:
                    return "columns";
                default:
                    return "samurai";
            }
        }

        std::uint64_t mix(std::uint64_t x)
        {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }

        // A number in [0, 1) that depends on the seed and the cell only, not on the process that holds it
        template <std::size_t d>
        double draw(std::uint64_t seed, std::size_t level, const std::array<int, d>& indices)
        {
            std::uint64_t h = mix(mix(seed) ^ level);
            for (const int i : indices)
            {
                h = mix(h ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(i)));
            }
            return static_cast<double>(h >> 11) / static_cast<double>(1ULL << 53);
        }

        // The cells of all the processes, on every process
        template <std::size_t d>
        CellArray<d> gather(const CellArray<d>& local)
        {
            auto global = samurai_test::gather_global_cells(local);
            mpi::communicator world;
            mpi::broadcast(world, global, 0);
            return global;
        }

        // The cells of each process refined or coarsened at random: a group of siblings all held by the
        // process may become their parent, any other cell may become its children.
        template <class Mesh>
        auto refine_and_coarsen(const Mesh& mesh, std::uint64_t seed, double p_refine, double p_coarsen)
        {
            constexpr std::size_t d = Mesh::dim;
            using mesh_id_t         = typename Mesh::mesh_id_t;
            using indices_t         = std::array<int, d>;

            std::set<std::pair<std::size_t, indices_t>> held;
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              indices_t indices;
                              std::copy(cell.indices.begin(), cell.indices.end(), indices.begin());
                              held.insert({cell.level, indices});
                          });
            CellList<d> cl;
            const auto add = [&](std::size_t level, const indices_t& indices)
            {
                xt::xtensor_fixed<int, xt::xshape<d - 1>> yz;
                std::copy(indices.begin() + 1, indices.end(), yz.begin());
                cl[level][yz].add_point(indices[0]);
            };
            const auto child = [](const indices_t& parent, std::size_t number)
            {
                indices_t indices;
                for (std::size_t k = 0; k < d; ++k)
                {
                    indices[k] = 2 * parent[k] + static_cast<int>((number >> k) & 1U);
                }
                return indices;
            };
            constexpr std::size_t nb_children = std::size_t{1} << d;
            for (const auto& [level, indices] : held)
            {
                indices_t parent;
                for (std::size_t k = 0; k < d; ++k)
                {
                    parent[k] = indices[k] >> 1;
                }
                bool can_coarsen = level > mesh.min_level();
                for (std::size_t c = 0; c < nb_children && can_coarsen; ++c)
                {
                    can_coarsen = held.contains({level, child(parent, c)});
                }
                if (can_coarsen && draw(seed + 1, level - 1, parent) < p_coarsen)
                {
                    add(level - 1, parent);
                }
                else if (level < mesh.max_level() && draw(seed, level, indices) < p_refine)
                {
                    for (std::size_t c = 0; c < nb_children; ++c)
                    {
                        add(level + 1, child(indices, c));
                    }
                }
                else
                {
                    add(level, indices);
                }
            }
            return CellArray<d>{cl, false};
        }

        // The graduation computed on the finest level, for a domain that is a rectangle and without
        // boundary contiguity: a cell of level below l is refined to level l, with its siblings, when it
        // lies within `width` cells of level l of a cell of level above l. Repeated until nothing changes.
        ca_t reference_graduation(const ca_t& cells, std::size_t width, const std::array<bool, dim>& is_periodic)
        {
            const std::size_t top = cells.max_level();
            const std::size_t low = cells.min_level();
            std::array<int, dim> lo{};
            std::array<int, dim> hi{};
            bool first = true;
            for_each_interval(cells,
                              [&](std::size_t level, const auto& interval, const auto& index)
                              {
                                  const auto s = top - level;
                                  const std::array<int, dim> a{interval.start << s, index[0] << s};
                                  const std::array<int, dim> b{interval.end << s, (index[0] + 1) << s};
                                  for (std::size_t d = 0; d < dim; ++d)
                                  {
                                      lo[d] = first ? a[d] : std::min(lo[d], a[d]);
                                      hi[d] = first ? b[d] : std::max(hi[d], b[d]);
                                  }
                                  first = false;
                              });
            const int nx = hi[0] - lo[0];
            const int ny = hi[1] - lo[1];
            // the level of the cell that holds each cell of the finest level
            std::vector<std::size_t> level_of(static_cast<std::size_t>(nx * ny));
            const auto at = [&](int i, int j) -> std::size_t&
            {
                return level_of[static_cast<std::size_t>(i + nx * j)];
            };
            for_each_interval(cells,
                              [&](std::size_t level, const auto& interval, const auto& index)
                              {
                                  const auto s = top - level;
                                  for (int j = (index[0] << s) - lo[1]; j < ((index[0] + 1) << s) - lo[1]; ++j)
                                  {
                                      for (int i = (interval.start << s) - lo[0]; i < (interval.end << s) - lo[0]; ++i)
                                      {
                                          at(i, j) = level;
                                      }
                                  }
                              });

            const int w  = static_cast<int>(width);
            bool changed = true;
            while (changed)
            {
                changed = false;
                for (std::size_t l = top - 1; l > low; --l)
                {
                    const auto s  = top - l;
                    const int nxl = nx >> s;
                    const int nyl = ny >> s;
                    std::vector<char> finer(static_cast<std::size_t>(nxl * nyl), 0);
                    for (int j = 0; j < ny; ++j)
                    {
                        for (int i = 0; i < nx; ++i)
                        {
                            if (at(i, j) > l)
                            {
                                finer[static_cast<std::size_t>((i >> s) + nxl * (j >> s))] = 1;
                            }
                        }
                    }
                    // the cells of level l required by the finer ones, gathered on their parent
                    std::vector<char> required(static_cast<std::size_t>((nxl / 2) * (nyl / 2)), 0);
                    for (int J = 0; J < nyl; ++J)
                    {
                        for (int I = 0; I < nxl; ++I)
                        {
                            if (finer[static_cast<std::size_t>(I + nxl * J)] == 0)
                            {
                                continue;
                            }
                            for (int dj = -w; dj <= w; ++dj)
                            {
                                for (int di = -w; di <= w; ++di)
                                {
                                    int ii = I + di;
                                    int jj = J + dj;
                                    if (is_periodic[0])
                                    {
                                        ii = (ii + nxl) % nxl;
                                    }
                                    if (is_periodic[1])
                                    {
                                        jj = (jj + nyl) % nyl;
                                    }
                                    if (ii >= 0 && ii < nxl && jj >= 0 && jj < nyl)
                                    {
                                        required[static_cast<std::size_t>((ii >> 1) + (nxl / 2) * (jj >> 1))] = 1;
                                    }
                                }
                            }
                        }
                    }
                    for (int j = 0; j < ny; ++j)
                    {
                        for (int i = 0; i < nx; ++i)
                        {
                            if (at(i, j) < l && required[static_cast<std::size_t>((i >> (s + 1)) + (nxl / 2) * (j >> (s + 1)))] != 0)
                            {
                                at(i, j) = l;
                                changed  = true;
                            }
                        }
                    }
                }
            }

            cl_t cl;
            for (std::size_t l = low; l <= top; ++l)
            {
                const auto s = top - l;
                for (int J = 0; J < (ny >> s); ++J)
                {
                    for (int I = 0; I < (nx >> s); ++I)
                    {
                        if (at(I << s, J << s) == l)
                        {
                            const int x = I + (lo[0] >> s);
                            cl[l][{J + (lo[1] >> s)}].add_interval({x, x + 1});
                        }
                    }
                }
            }
            return {cl, false};
        }

        template <int radius>
        void expect_the_graduation_of_the_whole_mesh(Decomposition decomposition, std::array<bool, dim> is_periodic, std::size_t width)
        {
            mpi::communicator world;
            const std::size_t min_level  = 2;
            const std::size_t max_level  = 7;
            const std::size_t iterations = 6;

            auto config = mesh_config<dim>()
                              .min_level(min_level)
                              .max_level(max_level)
                              .max_stencil_radius(radius)
                              .graduation_width(width)
                              .periodic(is_periodic)
                              .disable_args_parse();
            if constexpr (radius == 1)
            {
                config.disable_minimal_ghost_width();
            }

            using mesh_t = decltype(mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config));
            mesh_t mesh;
            if (decomposition == Decomposition::samurai)
            {
                // split at level 5, so that the subdomains do not follow the coarser cells
                auto uniform = config;
                uniform.start_level(5);
                mesh = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), uniform);
            }
            else
            {
                // the unit box of this process, at level 4
                const std::size_t start = 4;
                const double x          = decomposition == Decomposition::rows ? world.rank() : 0.;
                const double y          = decomposition == Decomposition::columns ? world.rank() : 0.;
                const Box<double, dim> box({x, y}, {x + 1., y + 1.});
                ca_t cells;
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    cells[level].set_origin_point({0., 0.});
                    cells[level].set_scaling_factor(1.);
                }
                cells[start] = LevelCellArray<dim>(start, box, {0., 0.}, 0.05, 1.);
                mesh         = mra::make_mesh(cells, config);
                if (is_periodic[0] || is_periodic[1])
                {
                    // the periodic images are taken across the box of the whole domain
                    mesh.box_like();
                    mesh = {cells, mesh};
                }
            }

            const std::vector<MPI_Subdomain<mesh_t>> no_neighbours;
            const bool contiguity = radius > 1 && !(is_periodic[0] && is_periodic[1]);
            long long added       = 0;
            std::size_t levels    = 0;
            for (std::size_t it = 0; it < iterations; ++it)
            {
                const ca_t cells = refine_and_coarsen(mesh, 1000 * it, 0.15, 0.5);

                ca_t graded = cells;
                make_graduation(graded,
                                mesh.domain_pyramid(),
                                mesh.mpi_neighbourhood(),
                                mesh.periodicity(),
                                mesh.graduation_width(),
                                mesh.max_stencil_radius(),
                                mesh.neighbourhood_scope());

                const ca_t whole_cells = gather(cells);
                const ca_t whole       = gather(graded);
                ca_t expected          = whole_cells;
                make_graduation(expected, mesh.domain_pyramid(), no_neighbours, mesh.periodicity(), width, radius);

                SCOPED_TRACE("iteration " + std::to_string(it));
                EXPECT_TRUE(samurai_test::same_cell_set(whole, expected)) << "the subdomains do not give the graduation of the whole mesh";
                if (!contiguity)
                {
                    EXPECT_TRUE(samurai_test::same_cell_set(whole, reference_graduation(whole_cells, width, is_periodic)))
                        << "the graduation is not the reference one";
                }
                added += static_cast<long long>(whole.nb_cells()) - static_cast<long long>(whole_cells.nb_cells());
                levels = std::max(levels, whole.max_level() - whole.min_level());

                mesh_t graded_mesh{graded, mesh};
                mesh.swap(graded_mesh);
            }
            // the test is not empty: the graduation did refine, on meshes of several levels
            EXPECT_GT(added, 0);
            EXPECT_GE(levels, 2U);
        }

        template <int radius>
        void expect_the_graduation_of_the_whole_mesh()
        {
            for (const auto decomposition : {Decomposition::rows, Decomposition::columns, Decomposition::samurai})
            {
                for (const auto is_periodic : {
                         std::array<bool, dim>{false, false},
                         std::array<bool, dim>{true,  false},
                         std::array<bool, dim>{true,  true }
                })
                {
                    for (const std::size_t width : {1U, 2U})
                    {
                        SCOPED_TRACE(name(decomposition) + " decomposition, periodic " + std::to_string(is_periodic[0])
                                     + std::to_string(is_periodic[1]) + ", width " + std::to_string(width));
                        expect_the_graduation_of_the_whole_mesh<radius>(decomposition, is_periodic, width);
                    }
                }
            }
        }

        enum class Domain
        {
            box,
            hole,   // the unit box without a box inside
            l_shape // the unit box without one of its corners
        };

        std::string name(Domain domain)
        {
            switch (domain)
            {
                case Domain::box:
                    return "box";
                case Domain::hole:
                    return "hole";
                default:
                    return "L-shape";
            }
        }

        // Whether a cell of level 3 of the unit box is in the domain
        template <std::size_t d>
        bool in_domain(Domain domain, const std::array<int, d>& indices)
        {
            const auto all = [&](auto&& condition)
            {
                return std::all_of(indices.begin(), indices.end(), condition);
            };
            switch (domain)
            {
                case Domain::box:
                    return true;
                case Domain::hole:
                    return !all(
                        [](int i)
                        {
                            return i >= 2 && i < 4;
                        });
                default:
                    return !all(
                        [](int i)
                        {
                            return i >= 4;
                        });
            }
        }

        // The cells of level 2 are dealt to the processes at random: the subdomains are scattered, each
        // one touches all the others, and their bounding boxes overlap.
        template <std::size_t d, int radius>
        void expect_the_graduation_of_the_whole_mesh_when_scattered(Domain domain, bool periodic_in_y, std::size_t max_level)
        {
            SCOPED_TRACE(name(domain) + ", dim " + std::to_string(d) + ", radius " + std::to_string(radius)
                         + (periodic_in_y ? ", periodic in y" : ""));
            mpi::communicator world;
            const std::size_t start = 3;
            std::array<bool, d> is_periodic{};
            is_periodic[1] = periodic_in_y;

            auto config = mesh_config<d>().min_level(2).max_level(max_level).max_stencil_radius(radius).periodic(is_periodic).disable_args_parse();
            if constexpr (radius == 1)
            {
                config.disable_minimal_ghost_width();
            }

            CellList<d> cl;
            for (int number = 0; number < (1 << (start * d)); ++number)
            {
                std::array<int, d> indices;
                std::array<int, d> block;
                for (std::size_t k = 0; k < d; ++k)
                {
                    indices[k] = (number >> (start * k)) & 7;
                    block[k]   = indices[k] >> 1;
                }
                const int owner = static_cast<int>(draw(7, 2, block) * world.size());
                if (owner == world.rank() && in_domain(domain, indices))
                {
                    xt::xtensor_fixed<int, xt::xshape<d - 1>> yz;
                    std::copy(indices.begin() + 1, indices.end(), yz.begin());
                    cl[start][yz].add_point(indices[0]);
                }
            }
            const CellArray<d> cells{cl, false};
            auto mesh    = mra::make_mesh(cells, config);
            using mesh_t = decltype(mesh);
            if (periodic_in_y)
            {
                // the periodic images are taken across the box of the whole domain
                mesh.box_like();
                mesh = {cells, mesh};
            }

            const std::vector<MPI_Subdomain<mesh_t>> no_neighbours;
            long long added = 0;
            for (std::size_t it = 0; it < 4; ++it)
            {
                const auto refined = refine_and_coarsen(mesh, 1000 * it, 0.1, 0.6);
                auto graded        = refined;
                make_graduation(graded,
                                mesh.domain_pyramid(),
                                mesh.mpi_neighbourhood(),
                                mesh.periodicity(),
                                mesh.graduation_width(),
                                mesh.max_stencil_radius(),
                                mesh.neighbourhood_scope());

                const auto whole_refined = gather(refined);
                const auto whole         = gather(graded);
                auto expected            = whole_refined;
                make_graduation(expected,
                                mesh.domain_pyramid(),
                                no_neighbours,
                                mesh.periodicity(),
                                mesh.graduation_width(),
                                mesh.max_stencil_radius());
                SCOPED_TRACE("iteration " + std::to_string(it));
                EXPECT_TRUE(samurai_test::same_cell_set(whole, expected)) << "the subdomains do not give the graduation of the whole mesh";
                added += static_cast<long long>(whole.nb_cells()) - static_cast<long long>(whole_refined.nb_cells());

                mesh_t graded_mesh{graded, mesh};
                mesh.swap(graded_mesh);
            }
            EXPECT_GT(added, 0);
        }

        template <std::size_t d, int radius>
        void expect_the_graduation_of_the_whole_mesh_when_scattered(std::size_t max_level)
        {
            for (const auto domain : {Domain::box, Domain::hole, Domain::l_shape})
            {
                expect_the_graduation_of_the_whole_mesh_when_scattered<d, radius>(domain, false, max_level);
            }
            expect_the_graduation_of_the_whole_mesh_when_scattered<d, radius>(Domain::box, true, max_level);
        }
    }

    TEST_F(graduation_parallel, radius_1_gives_the_graduation_of_the_whole_mesh)
    {
        expect_the_graduation_of_the_whole_mesh<1>();
    }

    TEST_F(graduation_parallel, radius_2_gives_the_graduation_of_the_whole_mesh)
    {
        expect_the_graduation_of_the_whole_mesh<2>();
    }

    TEST_F(graduation_parallel, radius_3_gives_the_graduation_of_the_whole_mesh)
    {
        expect_the_graduation_of_the_whole_mesh<3>();
    }

    TEST_F(graduation_parallel, scattered_subdomains_2d)
    {
        expect_the_graduation_of_the_whole_mesh_when_scattered<2, 1>(6);
        expect_the_graduation_of_the_whole_mesh_when_scattered<2, 2>(6);
        expect_the_graduation_of_the_whole_mesh_when_scattered<2, 3>(6);
        expect_the_graduation_of_the_whole_mesh_when_scattered<2, 5>(6);
    }

    TEST_F(graduation_parallel, scattered_subdomains_3d)
    {
        expect_the_graduation_of_the_whole_mesh_when_scattered<3, 1>(5);
        expect_the_graduation_of_the_whole_mesh_when_scattered<3, 2>(5);
        expect_the_graduation_of_the_whole_mesh_when_scattered<3, 3>(5);
        expect_the_graduation_of_the_whole_mesh_when_scattered<3, 5>(5);
    }
}
