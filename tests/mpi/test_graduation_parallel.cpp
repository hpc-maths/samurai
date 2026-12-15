// Copyright 2018-2025 the samurai's authors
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
        double draw(std::uint64_t seed, std::size_t level, int i, int j)
        {
            const std::uint64_t h = mix(mix(mix(mix(seed) ^ level) ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(i)))
                                        ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(j)));
            return static_cast<double>(h >> 11) / static_cast<double>(1ULL << 53);
        }

        void add_cells(cl_t& cl, const ca_t& ca)
        {
            for_each_interval(ca,
                              [&](std::size_t level, const auto& interval, const auto& index)
                              {
                                  cl[level][{index[0]}].add_interval(interval);
                              });
        }

        // The cells of all the processes
        ca_t gather(const ca_t& local)
        {
            mpi::communicator world;
            std::vector<ca_t> everyone;
            mpi::all_gather(world, local, everyone);
            cl_t cl;
            for (const auto& ca : everyone)
            {
                add_cells(cl, ca);
            }
            return {cl, false};
        }

        // The cells of each process refined or coarsened at random: a group of four siblings held by the
        // process may become their parent, any other cell may become its four children.
        template <class Mesh>
        ca_t refine_and_coarsen(const Mesh& mesh, std::uint64_t seed, double p_refine, double p_coarsen)
        {
            using mesh_id_t       = typename Mesh::mesh_id_t;
            const auto& current   = mesh[mesh_id_t::cells];
            const auto min_level  = mesh.min_level();
            const auto max_level  = mesh.max_level();
            using cell_t          = std::tuple<std::size_t, int, int>;
            std::set<cell_t> held = {};
            for_each_cell(current,
                          [&](const auto& cell)
                          {
                              held.insert({cell.level, cell.indices[0], cell.indices[1]});
                          });
            cl_t cl;
            for (const auto& [level, i, j] : held)
            {
                const int pi = i >> 1;
                const int pj = j >> 1;
                bool group   = level > min_level;
                for (int di = 0; di < 2 && group; ++di)
                {
                    for (int dj = 0; dj < 2 && group; ++dj)
                    {
                        group = held.contains({level, 2 * pi + di, 2 * pj + dj});
                    }
                }
                if (group && draw(seed + 1, level - 1, pi, pj) < p_coarsen)
                {
                    cl[level - 1][{pj}].add_interval({pi, pi + 1});
                }
                else if (level < max_level && draw(seed, level, i, j) < p_refine)
                {
                    cl[level + 1][{2 * j}].add_interval({2 * i, 2 * i + 2});
                    cl[level + 1][{2 * j + 1}].add_interval({2 * i, 2 * i + 2});
                }
                else
                {
                    cl[level][{j}].add_interval({i, i + 1});
                }
            }
            return {cl, false};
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

        bool same_cells(const ca_t& a, const ca_t& b)
        {
            for (std::size_t level = 0; level < ca_t::max_size; ++level)
            {
                if (!(difference(a[level], b[level]).empty() && difference(b[level], a[level]).empty()))
                {
                    return false;
                }
            }
            return true;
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
                for (std::size_t level = 0; level < ca_t::max_size; ++level)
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
                EXPECT_TRUE(same_cells(whole, expected)) << "the subdomains do not give the graduation of the whole mesh";
                if (!contiguity)
                {
                    EXPECT_TRUE(same_cells(whole, reference_graduation(whole_cells, width, is_periodic)))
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
}
