// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The interface of the entry tables (tables.hpp, tables/cell_ref.hpp): a
// stencil or children table gives a per-cell kernel the cells of a set
// expression, the same with and without tables, and the kernel reads and
// writes scalar and vector fields through CellRef.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

// First on purpose: the header users include compiles on its own.
#include <samurai/tables.hpp>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "entry_table_test_utils.hpp"

namespace samurai
{
    namespace
    {
        using test::fill_all;
        using test::same_bits;
        using test::with_adapted_field;
        using test::WithEntryTables;

        // A 2D mesh adapted around a blob that reaches the boundary, with a
        // Dirichlet B.C. and stencils up to radius 3.
        template <class Func>
        void with_adapted_mesh(Func&& f)
        {
            constexpr std::size_t dim = 2;
            auto config               = mesh_config<dim>().min_level(2).max_level(6).max_stencil_radius(3).disable_args_parse();
            auto mesh                 = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
            auto u                    = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              const double x = cell.center(0) - 0.1;
                              const double y = cell.center(1) - 0.3;
                              u[cell]        = std::exp(-100 * (x * x + y * y));
                          });
            make_bc<Dirichlet<1>>(u, 0.);
            make_MRAdapt(u)(mra_config().epsilon(1e-3));
            f(u);
        }

        using direction_t = DirectionVector<2>;

        // The stencils the tests lay: the cell alone, the cell and its next
        // cell along x, the cell and a cell far outside the mesh.
        const Stencil<1, 2> cell_alone{
            {0, 0}
        };
        const Stencil<2, 2> cell_and_next_x{
            {0, 0},
            {1, 0}
        };
        const Stencil<2, 2> cell_and_far_x{
            {0,    0},
            {1000, 0}
        };

        // A row of consecutive cells, from the storage index `first`.
        struct Rows1
        {
            std::size_t first;
            std::size_t len;
        };

        // The cells of `level` whose neighbour in `dir` is also a cell.
        auto cells_with_neighbour = samurai::stencil_table(
            [](const auto& mesh, std::size_t level, const direction_t& dir)
            {
                using mesh_id_t   = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                const auto& cells = mesh[mesh_id_t::cells][level];
                return intersection(cells, translate(cells, -dir));
            },
            cell_and_next_x);

        // How many times the set function below was called.
        std::size_t n_set_builds = 0;

        auto counted_cells = samurai::stencil_table(
            [](const auto& mesh, std::size_t level)
            {
                using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                ++n_set_builds;
                return intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::cells][level]);
            },
            cell_alone);
    }

    // A stencil table gives the cells for_each_stencil gives, in the same
    // order, with and without tables, and its parameters can be directions.
    TEST(stencil_table, same_cells_as_for_each_stencil)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const auto& mesh = u.mesh();
                using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                fill_all(u, 0.2);
                std::size_t n_compared = 0;
                for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
                {
                    for_each_cartesian_direction<2>(
                        [&](const auto& dir)
                        {
                            const Stencil<2, 2> stencil{
                                {0, 0},
                                {1, 0}
                            };
                            const auto& cells = mesh[mesh_id_t::cells][level];
                            auto set          = intersection(cells, translate(cells, -dir));
                            std::vector<std::size_t> expected;
                            for_each_stencil(mesh,
                                             set,
                                             make_stencil_analyzer(stencil),
                                             [&](const auto& s)
                                             {
                                                 expected.push_back(static_cast<std::size_t>(s[0].index));
                                                 expected.push_back(static_cast<std::size_t>(s[1].index));
                                             });
                            for (const bool tables : {true, false, true}) // records, traverses, reads
                            {
                                const WithEntryTables with(tables);
                                std::vector<std::size_t> seen;
                                for_each_entry(mesh,
                                               cells_with_neighbour(level, direction_t(dir)),
                                               [&](const auto& s)
                                               {
                                                   seen.push_back(s[0].index);
                                                   seen.push_back(s[1].index);
                                               });
                                EXPECT_EQ(seen, expected) << "level " << level << ", direction " << dir << ", tables " << tables;
                                n_compared += seen.size();
                            }
                        });
                }
                EXPECT_GT(n_compared, 0u);
            });
    }

    namespace
    {
        // The cells of `level` whose neighbour in `dir` is also a cell, with
        // that neighbour: the stencil follows the direction.
        template <std::size_t dim>
        auto cells_and_neighbour()
        {
            return samurai::stencil_table(
                [](const auto& mesh, std::size_t level, const DirectionVector<dim>& dir)
                {
                    using mesh_id_t   = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    const auto& cells = mesh[mesh_id_t::cells][level];
                    return intersection(cells, translate(cells, -dir));
                },
                [](std::size_t, const DirectionVector<dim>& dir)
                {
                    Stencil<2, dim> stencil;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        stencil(0, d) = 0;
                        stencil(1, d) = dir[d];
                    }
                    return stencil;
                });
        }

        template <std::size_t dim>
        void expect_same_cells_as_for_each_stencil(bool periodic)
        {
            with_adapted_field<dim>(periodic,
                                    [&](auto& u)
                                    {
                                        const auto& mesh   = u.mesh();
                                        using mesh_id_t    = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                                        const auto table   = cells_and_neighbour<dim>();
                                        std::size_t n_seen = 0;
                                        for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
                                        {
                                            for_each_cartesian_direction<dim>(
                                                [&](const auto& dir)
                                                {
                                                    Stencil<2, dim> stencil;
                                                    for (std::size_t d = 0; d < dim; ++d)
                                                    {
                                                        stencil(0, d) = 0;
                                                        stencil(1, d) = dir[d];
                                                    }
                                                    const auto& cells = mesh[mesh_id_t::cells][level];
                                                    auto set          = intersection(cells, translate(cells, -dir));
                                                    std::vector<std::size_t> expected;
                                                    for_each_stencil(mesh,
                                                                     set,
                                                                     make_stencil_analyzer(stencil),
                                                                     [&](const auto& s)
                                                                     {
                                                                         expected.push_back(static_cast<std::size_t>(s[0].index));
                                                                         expected.push_back(static_cast<std::size_t>(s[1].index));
                                                                     });
                                                    for (const bool tables : {true, false, true}) // records, traverses, reads
                                                    {
                                                        const WithEntryTables with(tables);
                                                        std::vector<std::size_t> seen;
                                                        for_each_entry(mesh,
                                                                       table(level, DirectionVector<dim>(dir)),
                                                                       [&](const auto& s)
                                                                       {
                                                                           seen.push_back(s[0].index);
                                                                           seen.push_back(s[1].index);
                                                                       });
                                                        EXPECT_EQ(seen, expected) << dim << "D, level " << level << ", direction " << dir
                                                                                  << ", tables " << tables;
                                                        n_seen += seen.size();
                                                    }
                                                });
                                        }
                                        EXPECT_GT(n_seen, 0u);
                                    });
        }
    }

    // The same, in 1D, 2D and 3D, on periodic meshes too.
    TEST(stencil_table, same_cells_as_for_each_stencil_in_every_dimension)
    {
        for (const bool periodic : {false, true})
        {
            expect_same_cells_as_for_each_stencil<1>(periodic);
            expect_same_cells_as_for_each_stencil<2>(periodic);
            expect_same_cells_as_for_each_stencil<3>(periodic);
        }
    }

    // After a real adaptation of the mesh, a table gives the cells of the new
    // mesh: the same as a traversal of the set without tables.
    TEST(stencil_table, cells_of_the_mesh_after_an_adaptation)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const WithEntryTables on(true);
                                  const auto table = cells_and_neighbour<2>();
                                  auto entries     = [&](std::size_t level)
                                  {
                                      std::vector<std::size_t> indices;
                                      for_each_entry(u.mesh(),
                                                     table(level, DirectionVector<2>{1, 0}),
                                                     [&](const auto& s)
                                                     {
                                                         indices.push_back(s[0].index);
                                                         indices.push_back(s[1].index);
                                                     });
                                      return indices;
                                  };
                                  const auto level  = u.mesh().max_level();
                                  const auto before = entries(level); // records the table

                                  // the ball moves: the mesh adapts around it
                                  for_each_cell(u.mesh(),
                                                [&](const auto& cell)
                                                {
                                                    const double x = cell.center(0) - 0.7;
                                                    const double y = cell.center(1) - 0.6;
                                                    u[cell]        = std::tanh(50 * (std::sqrt(x * x + y * y) - 0.2));
                                                });
                                  make_MRAdapt(u)(mra_config().epsilon(1e-3));

                                  const auto after = entries(level);
                                  std::vector<std::size_t> traversed;
                                  {
                                      const WithEntryTables off(false);
                                      traversed = entries(level);
                                  }
                                  EXPECT_EQ(after, traversed);
                                  EXPECT_NE(after, before);
                              });
    }

    // A family may hold state, have no default constructor and const members:
    // it is only copied into the keys of its table.
    namespace
    {
        struct TaggedCellFamily
        {
            const std::size_t tag;

            explicit TaggedCellFamily(std::size_t t)
                : tag(t)
            {
            }

            template <class...>
            using row_type = Rows1;

            template <class Mesh, class Set, class Emit, class... Params>
            void record(const Mesh& mesh, Set& set, Emit& emit, const Params&...) const
            {
                for_each_table_interval(mesh,
                                        set,
                                        [&](const auto& mi)
                                        {
                                            emit(Rows1{memory_offset(mesh, {mi.level, mi.i.start, mi.index}), mi.i.size()});
                                        });
            }

            template <class... Params>
            auto visitor(const Params&...) const
            {
                return [tag = tag](const Rows1& row, std::span<const std::size_t>, auto& kernel)
                {
                    for (std::size_t k = 0; k < row.len; ++k)
                    {
                        kernel(CellRef{row.first + k}, tag);
                    }
                };
            }
        };

        // An empty family without a default constructor.
        struct EmptyCellFamily
        {
            explicit EmptyCellFamily(int)
            {
            }

            template <class...>
            using row_type = Rows1;

            template <class Mesh, class Set, class Emit, class... Params>
            void record(const Mesh& mesh, Set& set, Emit& emit, const Params&... params) const
            {
                TaggedCellFamily{0}.record(mesh, set, emit, params...);
            }

            template <class... Params>
            auto visitor(const Params&...) const
            {
                return [](const Rows1& row, std::span<const std::size_t>, auto& kernel)
                {
                    for (std::size_t k = 0; k < row.len; ++k)
                    {
                        kernel(CellRef{row.first + k});
                    }
                };
            }
        };
    }

    TEST(stencil_table, families_with_state_and_without_default_constructor)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const auto& mesh = u.mesh();
                using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                auto set_fn      = [](const auto& m, std::size_t level)
                {
                    using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                    return self(m[m_id_t::cells][level]);
                };
                auto first   = table(set_fn, TaggedCellFamily{1});
                auto second  = table(set_fn, TaggedCellFamily{2});
                auto empty   = table(set_fn, EmptyCellFamily{0});
                const auto l = mesh.max_level();
                for (const bool tables : {true, false})
                {
                    const WithEntryTables with(tables);
                    std::size_t sum_1   = 0;
                    std::size_t sum_2   = 0;
                    std::size_t n_empty = 0;
                    for_each_entry(mesh,
                                   first(l),
                                   [&](CellRef, std::size_t tag)
                                   {
                                       sum_1 += tag;
                                   });
                    for_each_entry(mesh,
                                   second(l),
                                   [&](CellRef, std::size_t tag)
                                   {
                                       sum_2 += tag;
                                   });
                    for_each_entry(mesh,
                                   empty(l),
                                   [&](CellRef)
                                   {
                                       ++n_empty;
                                   });
                    const auto n_cells = mesh[mesh_id_t::cells][l].nb_cells();
                    EXPECT_EQ(sum_1, n_cells) << "tables " << tables; // the tag of each table: two keys
                    EXPECT_EQ(sum_2, 2 * n_cells) << "tables " << tables;
                    EXPECT_EQ(n_empty, n_cells) << "tables " << tables;
                }
            });
    }

    // A set function may return a level cell array: the table gives the same
    // cells as with the set expression it is built from.
    TEST(stencil_table, set_function_returning_a_level_cell_array)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const auto& mesh = u.mesh();
                auto as_lca      = stencil_table(
                    [](const auto& m, std::size_t level, const direction_t& dir)
                    {
                        using mesh_t      = std::decay_t<decltype(m)>;
                        const auto& cells = m[mesh_t::mesh_id_t::cells][level];
                        return typename mesh_t::lca_type(intersection(cells, translate(cells, -dir)));
                    },
                    cell_and_next_x);
                std::size_t n_seen = 0;
                for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
                {
                    for (const bool tables : {true, false})
                    {
                        const WithEntryTables with(tables);
                        std::vector<std::size_t> expected;
                        std::vector<std::size_t> seen;
                        for_each_entry(mesh,
                                       cells_with_neighbour(level, direction_t{1, 0}),
                                       [&](const auto& s)
                                       {
                                           expected.push_back(s[1].index);
                                       });
                        for_each_entry(mesh,
                                       as_lca(level, direction_t{1, 0}),
                                       [&](const auto& s)
                                       {
                                           seen.push_back(s[1].index);
                                       });
                        EXPECT_EQ(seen, expected) << "level " << level;
                        n_seen += seen.size();
                    }
                }
                EXPECT_GT(n_seen, 0u);
            });
    }

    // A table is recorded once per parameters, and rebuilt at each call without tables.
    TEST(stencil_table, recorded_once_per_parameters)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const WithEntryTables on(true);
                auto mesh         = u.mesh(); // a copy: no table yet
                const auto level  = mesh.max_level();
                std::size_t count = 0;
                auto kernel       = [&](const auto&)
                {
                    ++count;
                };
                n_set_builds = 0;
                for_each_entry(mesh, counted_cells(level), kernel);
                for_each_entry(mesh, counted_cells(level), kernel);
                EXPECT_EQ(n_set_builds, 1u);
                EXPECT_EQ(count, 2 * mesh[decltype(mesh)::mesh_id_t::cells][level].nb_cells());
                for_each_entry(mesh, counted_cells(level - 1), kernel);
                EXPECT_EQ(n_set_builds, 2u); // other parameters, other table
                {
                    const WithEntryTables off(false);
                    for_each_entry(mesh, counted_cells(level), kernel);
                    for_each_entry(mesh, counted_cells(level), kernel);
                    EXPECT_EQ(n_set_builds, 4u);
                }
            });
    }

    // A children table gives the cells project_bc averages into the outer
    // ghosts (a field projection), children two levels down included: with
    // the kernel a user writes, the same bits.
    TEST(stencil_table, children_table_gives_the_cells_project_bc_averages)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const auto& mesh = u.mesh();
                using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                auto bc_ghosts   = children_table(
                    [](const auto& m, std::size_t level, const direction_t& dir, int layer)
                    {
                        using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                        auto outside = difference(translate(m.get_union()[level], layer * dir),
                                                  translate(m.domain(level), (layer - 1) * dir));
                        return intersection(outside, m[m_id_t::reference][level]).on(level);
                    },
                    2);

                for (const bool tables : {true, false})
                {
                    const WithEntryTables with(tables);
                    fill_all(u, 0.5);
                    auto by_library       = u;
                    auto by_user          = u;
                    std::size_t n_entries = 0;
                    for (std::size_t level = mesh.max_level(); level-- > mesh.min_level() - 1;)
                    {
                        for_each_cartesian_direction<2>(
                            [&](const auto& dir)
                            {
                                for (int layer = 1; layer <= 2; ++layer)
                                {
                                    project_bc(level, dir, layer, by_library);
                                    for_each_entry(mesh,
                                                   bc_ghosts(level, direction_t(dir), layer),
                                                   [&](const auto& e)
                                                   {
                                                       double sum = 0;
                                                       for (auto c : e.children)
                                                       {
                                                           sum += by_user[c];
                                                       }
                                                       if (!e.children.empty())
                                                       {
                                                           sum /= static_cast<double>(e.children.size());
                                                       }
                                                       by_user[e.cell] = sum;
                                                       ++n_entries;
                                                   });
                                }
                            });
                    }
                    EXPECT_TRUE(same_bits(by_library, by_user)) << "tables " << tables;
                    EXPECT_GT(n_entries, 0u) << "tables " << tables;
                }

                // children two levels down are among them
                std::size_t n_two_down = 0;
                for (std::size_t level = mesh.max_level(); level-- > mesh.min_level() - 1;)
                {
                    for_each_cartesian_direction<2>(
                        [&](const auto& dir)
                        {
                            for (int layer = 1; layer <= 2; ++layer)
                            {
                                const auto mine = detail::record_entries(mesh, bc_ghosts(level, direction_t(dir), layer));
                                for (std::size_t k = 0; k < mine.entries.size(); ++k)
                                {
                                    const auto& children = mine.entries[k].children;
                                    if (children.count > 0)
                                    {
                                        const auto& fine = mesh[mesh_id_t::reference][level + 2];
                                        const auto first = mine.pool[children.first];
                                        for_each_interval(fine,
                                                          [&](std::size_t, const auto& i, const auto&)
                                                          {
                                                              const auto start = static_cast<std::size_t>(i.index + i.start);
                                                              n_two_down += first >= start && first < start + i.size() ? std::size_t{1}
                                                                                                                       : std::size_t{0};
                                                          });
                                    }
                                }
                            }
                        });
                }
                EXPECT_GT(n_two_down, 0u);
            });
    }

    // The ghosts selected as childless are those whose entry in the table of the projection has no children,
    // on a mesh where some ghosts have their children two levels down.
    TEST(stencil_table, childless_ghosts_are_those_of_the_projection_table)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const auto& mesh = u.mesh();
                using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;

                std::size_t n_two_down = 0;
                for (std::size_t level = 0; level < mesh.max_level(); ++level)
                {
                    for_each_cartesian_direction<2>(
                        [&](const auto& dir)
                        {
                            for (std::size_t layer = 1; layer <= detail::outer_half_ghost_width(mesh); ++layer)
                            {
                                const auto ghosts = detail::childless_bc_ghosts(mesh, level, direction_t(dir), layer);
                                std::vector<std::size_t> selected;
                                auto selection = intersection(mesh[mesh_id_t::reference][level], ghosts);
                                for_each_cell(mesh,
                                              selection,
                                              [&](const auto& cell)
                                              {
                                                  selected.push_back(static_cast<std::size_t>(cell.index));
                                              });

                                const auto childless = [&](const auto& table)
                                {
                                    std::vector<std::size_t> cells;
                                    for (const auto& entry : detail::record_entries(mesh, table(level, direction_t(dir), layer)).entries)
                                    {
                                        if (entry.children.count == 0)
                                        {
                                            cells.push_back(entry.cell);
                                        }
                                    }
                                    return cells;
                                };
                                EXPECT_EQ(selected, childless(detail::bc_projection_table<2>())) << "level " << level << ", layer " << layer;

                                const auto one_level_down = children_table(
                                    [](const auto& m, std::size_t l, const direction_t& d, std::size_t k)
                                    {
                                        return detail::bc_projection_ghosts(m, detail::MeshCellSets{m}, l, d, static_cast<int>(k));
                                    },
                                    1);
                                n_two_down += childless(one_level_down).size() - selected.size();
                            }
                        });
                }
                EXPECT_GT(n_two_down, 0u);
            });
    }

    // A children table refuses a cell of the set that is not in the reference mesh.
    TEST(stencil_table, children_of_a_cell_outside_the_reference)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const auto& mesh = u.mesh();
                auto beyond      = children_table(
                    [](const auto& m, std::size_t level)
                    {
                        using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                        return translate(m[m_id_t::reference][level], direction_t{1000, 0});
                    });
                for (const bool tables : {true, false})
                {
                    const WithEntryTables with(tables);
                    EXPECT_THROW(for_each_entry(mesh, beyond(mesh.max_level()), [](const auto&) {}), std::out_of_range);
                }
                const auto shifted = translate(mesh[std::decay_t<decltype(mesh)>::mesh_id_t::reference][mesh.min_level()],
                                               direction_t{1000, 0});
                EXPECT_THROW(std::ignore = detail::cells_without_children(mesh, mesh.min_level(), shifted, 1), std::out_of_range);
            });
    }

    // Through CellRef, a vector field cell is a proxy: read, it is a value;
    // assigned, it copies values, from another cell too.
    TEST(stencil_table, vector_field_cells)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                auto v = make_vector_field<double, 3>("v", u.mesh());
                fill_all(v, 0.3);
                const CellRef a{3};
                const CellRef b{7};
                const CellRef c{11};

                const CellValue<double, 3> va = v[a];
                const CellValue<double, 3> vb = v[b];

                v[c] = v[a] - v[b] * 2.0;
                for (std::size_t n = 0; n < 3; ++n)
                {
                    EXPECT_EQ(v[c][n], va[n] - vb[n] * 2.0);
                }

                // a named proxy is refused by every operation: a CellValue is a copy
                using proxy_t = decltype(v[a]);
                static_assert(!requires(proxy_t& p) { p[0]; });
                static_assert(!requires(proxy_t& p) { p + p; });
                static_assert(!requires(proxy_t& p, proxy_t&& q) { std::move(q) = p; });
                static_assert(!requires(proxy_t& p) { CellValue<double, 3>(p); });
                const CellValue<double, 3> copy = v[a];
                v[a]                            = v[b]; // copies the values of b into a
                for (std::size_t n = 0; n < 3; ++n)
                {
                    EXPECT_EQ(v[a][n], vb[n]);
                    EXPECT_EQ(copy[n], va[n]);
                }
                v[b][0] = 42.;
                EXPECT_EQ(v[a][0], vb[0]);

                auto sum = zero_value(v);
                sum += v[a];
                sum += v[c];
                sum /= 2.;
                v[a] = sum;
                for (std::size_t n = 0; n < 3; ++n)
                {
                    EXPECT_EQ(v[a][n], (vb[n] + (va[n] - vb[n] * 2.0)) / 2.);
                }

                // a number goes to each component; cells multiply component by component
                v[c] = 2.;
                v[c] += v[a] * v[a];
                for (std::size_t n = 0; n < 3; ++n)
                {
                    EXPECT_DOUBLE_EQ(v[c][n], 2. + v[a][n] * v[a][n]); // FMA may round the reference once
                }

                // a copy is assigned a number as a cell is, so the same accumulator
                // code works on scalar and vector fields
                auto accumulate = [&](auto& f)
                {
                    auto acc = zero_value(f);
                    acc      = 1.;
                    acc += f[a];
                    f[c] = acc;
                };
                accumulate(u);
                accumulate(v);
                EXPECT_EQ(u[c], 1. + u[a]);
                for (std::size_t n = 0; n < 3; ++n)
                {
                    EXPECT_EQ(v[c][n], 1. + v[a][n]);
                }

                // a number taken from the destination is read once: (2, 4, 6) / 2
                v[c] = CellValue<double, 3>{
                    {2., 4., 6.}
                };
                v[c] /= v[c][0];
                EXPECT_EQ(v[c][0], 1.);
                EXPECT_EQ(v[c][1], 2.);
                EXPECT_EQ(v[c][2], 3.);

                // std::move does not let a named proxy through either
                static_assert(!requires(proxy_t& p, proxy_t&& q) { std::move(q) = std::move(p); });
                static_assert(!requires(proxy_t& p) { std::move(p) * 2.; });
                static_assert(!requires(proxy_t& p) { CellValue<double, 3>(std::move(p)); });

                // cell_value_t: a copy of a cell, of a scalar or a vector field
                const cell_value_t<decltype(v)> kept_v = v[a];
                const cell_value_t<decltype(u)> kept_u = u[a];
                static_assert(std::is_same_v<std::remove_cv_t<decltype(kept_v)>, CellValue<double, 3>>);
                static_assert(std::is_same_v<std::remove_cv_t<decltype(kept_u)>, double>);
                EXPECT_EQ(kept_v[0], v[a][0]);
                EXPECT_EQ(kept_u, u[a]);

                // narrow integers are promoted, as on a scalar field
                auto v8 = make_vector_field<std::uint8_t, 2>("v8", u.mesh(), std::uint8_t{200});
                auto s8 = make_scalar_field<std::uint8_t>("s8", u.mesh(), std::uint8_t{200});
                v8[c]   = (v8[a] + v8[b]) / 2;
                s8[c]   = static_cast<std::uint8_t>((s8[a] + s8[b]) / 2);
                EXPECT_EQ(v8[c][0], s8[c]);
                EXPECT_EQ(v8[c][1], 200);

                // mixed types compute in the type of the same expression on numbers
                auto vi = make_vector_field<int, 2>("vi", u.mesh(), 0);
                auto si = make_scalar_field<int>("si", u.mesh(), 0);
                vi[a]   = CellValue<int, 2>{
                    {4, 4}
                };
                vi[b] = CellValue<int, 2>{
                    {6, 6}
                };
                si[a] = 4;
                si[b] = 6;
                si[c] = static_cast<int>(0.5 * (si[a] + si[b]));
                vi[c] = 0.5 * (vi[a] + vi[b]);
                EXPECT_EQ(si[c], 5);
                EXPECT_EQ(vi[c][0], 5);
                EXPECT_EQ(vi[c][1], 5);

                // a scalar field cell is a reference to its value
                auto& value = u[a];
                value       = 5.;
                EXPECT_EQ(u.data()[a.index], 5.);
                EXPECT_EQ(zero_value(u), 0.);
            });
    }

    // The same kernel text works on scalar and vector fields, a vector field with one
    // component included: its cells are CellValue<double, 1>, not numbers.
    template <std::size_t n_comp>
    void check_same_kernel_on_scalar_and_vector_fields()
    {
        for (const bool tables : {true, false}) // with and without tables
        {
            const WithEntryTables with(tables);
            SCOPED_TRACE(tables ? "with tables" : "without tables");
            SCOPED_TRACE(n_comp);
            with_adapted_mesh(
                [](auto& u)
                {
                    const auto& mesh = u.mesh();
                    auto v           = make_vector_field<double, n_comp>("v", mesh);
                    static_assert(std::is_same_v<decltype(zero_value(v)), CellValue<double, n_comp>>);
                    static_assert(std::is_same_v<cell_value_t<decltype(v)>, CellValue<double, n_comp>>);
                    for (std::size_t k = 0; k < u.array().size(); ++k)
                    {
                        u.data()[k] = std::cos(0.1 * static_cast<double>(k));
                        for (std::size_t n = 0; n < n_comp; ++n)
                        {
                            v.data()[n_comp * k + n] = static_cast<double>(1u << n) * u.data()[k];
                        }
                    }
                    auto du             = make_scalar_field<double>("du", mesh, 0.);
                    auto dv             = make_vector_field<double, n_comp>("dv", mesh, 0.);
                    std::size_t n_calls = 0;
                    auto difference     = [&](auto& d, const auto& f)
                    {
                        return [&](const auto& s)
                        {
                            const cell_value_t<std::remove_cvref_t<decltype(f)>> here = f[s[0]];
                            d[s[0]]                                                   = f[s[1]] - here;
                            ++n_calls;
                        };
                    };
                    for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
                    {
                        for_each_entry(mesh, cells_with_neighbour(level, direction_t{1, 0}), difference(du, u));
                        for_each_entry(mesh, cells_with_neighbour(level, direction_t{1, 0}), difference(dv, v));
                    }
                    bool same = true;
                    for (std::size_t k = 0; k < u.array().size(); ++k)
                    {
                        for (std::size_t n = 0; n < n_comp; ++n)
                        {
                            same = same && dv.data()[n_comp * k + n] == static_cast<double>(1u << n) * du.data()[k];
                        }
                    }
                    EXPECT_TRUE(same);
                    EXPECT_GT(n_calls, 0u);
                });
        }
    }

    TEST(stencil_table, same_kernel_on_scalar_and_vector_fields)
    {
        check_same_kernel_on_scalar_and_vector_fields<1>();
        check_same_kernel_on_scalar_and_vector_fields<2>();
    }

    namespace
    {
        // How many times the set function of `layered_cells` was called.
        std::size_t n_layered_builds = 0;

        // The cells of `level` with the cell `layer` cells further along x:
        // the stencil is computed from the parameters.
        auto layered_cells = samurai::stencil_table(
            [](const auto& mesh, std::size_t level, std::size_t)
            {
                using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                ++n_layered_builds;
                return intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::cells][level]);
            },
            [](std::size_t, std::size_t layer)
            {
                Stencil<2, 2> stencil;
                stencil(0, 0) = 0;
                stencil(0, 1) = 0;
                stencil(1, 0) = static_cast<int>(layer);
                stencil(1, 1) = 0;
                return stencil;
            },
            MissingCells::skip);

        // A family written outside the library: each cell of the set, alone.
        struct CellFamily
        {
            template <class...>
            using row_type = Rows1;

            template <class Mesh, class Set, class Emit, class... Params>
            void record(const Mesh& mesh, Set& set, Emit& emit, const Params&...) const
            {
                for_each_table_interval(mesh,
                                        set,
                                        [&](const auto& mesh_interval)
                                        {
                                            emit(Rows1{memory_offset(mesh, {mesh_interval.level, mesh_interval.i.start, mesh_interval.index}),
                                                       mesh_interval.i.size()});
                                        });
            }

            template <class... Params>
            auto visitor(const Params&...) const
            {
                return [](const Rows1& row, std::span<const std::size_t>, auto& kernel)
                {
                    for (std::size_t k = 0; k < row.len; ++k)
                    {
                        kernel(CellRef{row.first + k});
                    }
                };
            }
        };
    }

    // A LevelStencil reaches the parent of each cell; MissingCells::skip
    // leaves out the cells whose stencil is not complete.
    TEST(stencil_table, level_stencil_and_missing_cells)
    {
        for (const bool tables : {true, false}) // with and without tables
        {
            const WithEntryTables with(tables);
            SCOPED_TRACE(tables ? "with tables" : "without tables");
            with_adapted_mesh(
                [](auto& u)
                {
                    const auto& mesh = u.mesh();
                    using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    LevelStencil<2, 2> stencil{
                        {0, -1},
                        {}
                    };
                    stencil.offsets.fill(0);
                    auto cells_and_parents = stencil_table(
                        [](const auto& m, std::size_t level)
                        {
                            using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                            return self(m[m_id_t::cells][level]);
                        },
                        stencil,
                        MissingCells::skip);
                    std::size_t n_checked = 0;
                    for (std::size_t level = mesh.min_level() + 1; level <= mesh.max_level(); ++level)
                    {
                        std::size_t n_with_parent = 0;
                        for_each_cell(mesh[mesh_id_t::cells][level],
                                      [&](const auto& cell)
                                      {
                                          xt::xtensor_fixed<int, xt::xshape<2>> parent{cell.indices[0] >> 1, cell.indices[1] >> 1};
                                          n_with_parent += find(mesh[mesh_id_t::reference][level - 1], parent) >= 0 ? std::size_t{1}
                                                                                                                    : std::size_t{0};
                                      });
                        std::size_t n_entries = 0;
                        for_each_entry(mesh,
                                       cells_and_parents(level),
                                       [&](const auto& s)
                                       {
                                           const auto x = static_cast<int>(s.coords[0]);
                                           const auto y = static_cast<int>(s.coords[1]);
                                           EXPECT_EQ(s[0].index, memory_offset(mesh, {level, x, xt::xtensor_fixed<int, xt::xshape<1>>{y}}));
                                           EXPECT_EQ(s[1].index,
                                                     memory_offset(mesh, {level - 1, x >> 1, xt::xtensor_fixed<int, xt::xshape<1>>{y >> 1}}));
                                           ++n_entries;
                                       });
                        EXPECT_EQ(n_entries, n_with_parent) << "level " << level;
                        n_checked += n_entries;
                    }
                    EXPECT_GT(n_checked, 0u);

                    // a finer stencil: the first two children of each cell along x
                    LevelStencil<3, 2> children_along_x{
                        {0, 1, 1},
                        {}
                    };
                    children_along_x.offsets.fill(0);
                    children_along_x.offsets(2, 0) = 1;
                    auto cells_and_children        = stencil_table(
                        [](const auto& m, std::size_t level)
                        {
                            using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                            return self(m[m_id_t::reference][level]);
                        },
                        children_along_x,
                        MissingCells::skip);
                    std::size_t n_with_children = 0;
                    for (std::size_t level = mesh.min_level(); level < mesh.max_level(); ++level)
                    {
                        std::size_t expected = 0;
                        for_each_cell(mesh[mesh_id_t::reference][level],
                                      [&](const auto& cell)
                                      {
                                          xt::xtensor_fixed<int, xt::xshape<2>> first{2 * cell.indices[0], 2 * cell.indices[1]};
                                          xt::xtensor_fixed<int, xt::xshape<2>> second{2 * cell.indices[0] + 1, 2 * cell.indices[1]};
                                          const auto& fine = mesh[mesh_id_t::reference][level + 1];
                                          expected += find(fine, first) >= 0 && find(fine, second) >= 0 ? std::size_t{1} : std::size_t{0};
                                      });
                        std::size_t n_entries = 0;
                        for_each_entry(mesh,
                                       cells_and_children(level),
                                       [&](const auto& s)
                                       {
                                           const auto x = static_cast<int>(s.coords[0]);
                                           const xt::xtensor_fixed<int, xt::xshape<1>> y{static_cast<int>(2 * s.coords[1])};
                                           EXPECT_EQ(s[1].index, memory_offset(mesh, {level + 1, 2 * x, y}));
                                           EXPECT_EQ(s[2].index, memory_offset(mesh, {level + 1, 2 * x + 1, y}));
                                           ++n_entries;
                                       });
                        EXPECT_EQ(n_entries, expected) << "level " << level;
                        n_with_children += n_entries;
                    }
                    EXPECT_GT(n_with_children, 0u);

                    // a stencil cell far outside the mesh: no entry at all
                    auto too_far = stencil_table(
                        [](const auto& m, std::size_t level)
                        {
                            using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                            return self(m[m_id_t::cells][level]);
                        },
                        cell_and_far_x,
                        MissingCells::skip);
                    std::size_t n_far = 0;
                    for_each_entry(mesh,
                                   too_far(mesh.max_level()),
                                   [&](const auto&)
                                   {
                                       ++n_far;
                                   });
                    EXPECT_EQ(n_far, 0u);

                    // without MissingCells::skip, the table refuses such a cell
                    auto too_far_refused = stencil_table(
                        [](const auto& m, std::size_t level)
                        {
                            using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                            return self(m[m_id_t::cells][level]);
                        },
                        cell_and_far_x);
                    EXPECT_THROW(for_each_entry(mesh, too_far_refused(mesh.max_level()), [](const auto&) {}), std::out_of_range);
                });
        }
    }

    // With a stencil function, the parameters alone name the table, and the
    // stencil follows them.
    TEST(stencil_table, stencil_computed_from_the_parameters)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const WithEntryTables on(true);
                auto mesh        = u.mesh(); // a copy: no table yet
                const auto level = mesh.max_level();
                n_layered_builds = 0;
                for (const std::size_t layer : {std::size_t{1}, std::size_t{2}, std::size_t{1}})
                {
                    std::size_t n_entries = 0;
                    for_each_entry(mesh,
                                   layered_cells(level, layer),
                                   [&](const auto& s)
                                   {
                                       // on one level, cells of the same row follow each other in storage
                                       if (s[1].index > s[0].index && s[1].index - s[0].index == layer)
                                       {
                                           ++n_entries;
                                       }
                                   });
                    EXPECT_GT(n_entries, 0u) << "layer " << layer;
                }
                EXPECT_EQ(n_layered_builds, 2u); // layer 1 recorded once, then read
            });
    }

    // A family written outside the library plugs into table and for_each_entry.
    TEST(stencil_table, user_defined_family)
    {
        for (const bool tables : {true, false}) // with and without tables
        {
            const WithEntryTables with(tables);
            SCOPED_TRACE(tables ? "with tables" : "without tables");
            with_adapted_mesh(
                [](auto& u)
                {
                    const auto& mesh = u.mesh();
                    using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    auto cells       = table(
                        [](const auto& m, std::size_t level)
                        {
                            using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                            return self(m[m_id_t::cells][level]);
                        },
                        CellFamily{});
                    for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
                    {
                        std::vector<std::size_t> expected;
                        if (mesh[mesh_id_t::cells][level].nb_cells() > 0) // for_each_cell does not take an empty level
                        {
                            for_each_cell(mesh[mesh_id_t::cells][level],
                                          [&](const auto& cell)
                                          {
                                              expected.push_back(static_cast<std::size_t>(cell.index));
                                          });
                        }
                        std::vector<std::size_t> seen;
                        for_each_entry(mesh,
                                       cells(level),
                                       [&](CellRef c)
                                       {
                                           seen.push_back(c.index);
                                       });
                        EXPECT_EQ(seen, expected) << "level " << level;
                    }
                });
        }
    }

    // A table without parameters, of a family without state.
    TEST(stencil_table, table_without_parameters)
    {
        for (const bool tables : {true, false}) // with and without tables
        {
            const WithEntryTables with(tables);
            SCOPED_TRACE(tables ? "with tables" : "without tables");
            with_adapted_mesh(
                [](auto& u)
                {
                    const auto& mesh = u.mesh();
                    using mesh_id_t  = typename std::decay_t<decltype(mesh)>::mesh_id_t;
                    auto finest      = table(
                        [](const auto& m)
                        {
                            using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                            return self(m[m_id_t::cells][m.max_level()]);
                        },
                        CellFamily{});
                    std::size_t n_seen = 0;
                    for_each_entry(mesh,
                                   finest(),
                                   [&](CellRef)
                                   {
                                       ++n_seen;
                                   });
                    EXPECT_EQ(n_seen, mesh[mesh_id_t::cells][mesh.max_level()].nb_cells());
                });
        }
    }

    // A stencil cell across a gap of the reference row gets its own storage
    // index, and s.coords follows the cells across the gap.
    TEST(stencil_table, stencil_across_a_gap_of_the_reference)
    {
        for (const bool tables : {true, false}) // with and without tables
        {
            const WithEntryTables with(tables);
            SCOPED_TRACE(tables ? "with tables" : "without tables");
            CellList<1> cl;
            cl[6][{}].add_interval({0, 8});
            cl[3][{}].add_interval({1, 7});
            cl[6][{}].add_interval({56, 64});
            auto mesh       = mra::make_mesh(cl, mesh_config<1>().min_level(3).max_level(6).disable_args_parse());
            using mesh_id_t = typename decltype(mesh)::mesh_id_t;
            std::map<std::ptrdiff_t, std::size_t> storage;
            for_each_interval(mesh[mesh_id_t::reference],
                              [&](std::size_t level, const auto& i, const auto&)
                              {
                                  for (auto x = i.start; level == 6 && x < i.end; ++x)
                                  {
                                      storage[x] = static_cast<std::size_t>(i.index + x);
                                  }
                              });
            auto across = stencil_table(
                [](const auto& m, std::size_t level)
                {
                    using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                    return intersection(m[m_id_t::reference][level], translate(m[m_id_t::reference][level], DirectionVector<1>{-45}));
                },
                Stencil<2, 1>{{0}, {45}});
            auto all = stencil_table(
                [](const auto& m, std::size_t level)
                {
                    using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                    return self(m[m_id_t::reference][level]);
                },
                Stencil<1, 1>{{0}});
            std::size_t n_across = 0;
            for_each_entry(mesh,
                           across(std::size_t{6}),
                           [&](const auto& s)
                           {
                               EXPECT_EQ(s[0].index, storage.at(s.coords[0]));
                               EXPECT_EQ(s[1].index, storage.at(s.coords[0] + 45));
                               ++n_across;
                           });
            EXPECT_GT(n_across, 0u);
            std::size_t n_all = 0;
            for_each_entry(mesh,
                           all(std::size_t{6}),
                           [&](const auto& s)
                           {
                               EXPECT_EQ(s[0].index, storage.at(s.coords[0])) << "x = " << s.coords[0];
                               ++n_all;
                           });
            EXPECT_EQ(n_all, storage.size());
        }
    }

    // A level stencil below level 0 skips its cells, or is refused without
    // MissingCells::skip.
    TEST(stencil_table, levels_out_of_the_reference_mesh)
    {
        for (const bool tables : {true, false}) // with and without tables
        {
            const WithEntryTables with(tables);
            SCOPED_TRACE(tables ? "with tables" : "without tables");
            CellList<1> cl;
            cl[0][{}].add_interval({0, 1});
            auto mesh       = mra::make_mesh(cl, mesh_config<1>().min_level(0).max_level(3).disable_args_parse());
            using mesh_id_t = typename decltype(mesh)::mesh_id_t;
            ASSERT_GT(mesh[mesh_id_t::reference][0].nb_cells(), 0u);
            LevelStencil<2, 1> cell_and_parent{
                {0, -1},
                {}
            };
            cell_and_parent.offsets.fill(0);
            auto parents = stencil_table(
                [](const auto& m, std::size_t level)
                {
                    using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                    return self(m[m_id_t::reference][level]);
                },
                cell_and_parent,
                MissingCells::skip);
            std::size_t n_level_0 = 0;
            for_each_entry(mesh,
                           parents(std::size_t{0}),
                           [&](const auto&)
                           {
                               ++n_level_0;
                           });
            EXPECT_EQ(n_level_0, 0u);
            auto parents_refused = stencil_table(
                [](const auto& m, std::size_t level)
                {
                    using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                    return self(m[m_id_t::reference][level]);
                },
                cell_and_parent);
            EXPECT_THROW(for_each_entry(mesh, parents_refused(std::size_t{0}), [](const auto&) {}), std::out_of_range);
        }
    }

    namespace
    {
        // How many times the set function of integer_parameters was called.
        std::size_t n_shifted_builds = 0;
    }

    namespace
    {
        // A stencil type of a user, derived from LevelStencil: the cell and its parent.
        struct CellAndParent : LevelStencil<2, 2>
        {
            CellAndParent()
                : LevelStencil<2, 2>{
                      {0, -1},
                      {}
            }
            {
                offsets.fill(0);
            }
        };
    }

    // A stencil function returning a type derived from LevelStencil gives the
    // cells of the same stencil given as a value.
    TEST(stencil_table, stencil_function_returning_a_derived_level_stencil)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const auto& mesh = u.mesh();
                auto set_fn      = [](const auto& m, std::size_t level)
                {
                    using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                    return self(m[m_id_t::cells][level]);
                };
                auto by_value    = stencil_table(set_fn, CellAndParent{}, MissingCells::skip);
                auto by_function = stencil_table(
                    set_fn,
                    [](std::size_t)
                    {
                        return CellAndParent{};
                    },
                    MissingCells::skip);
                std::size_t n_seen = 0;
                for (const bool tables : {true, false})
                {
                    const WithEntryTables with(tables);
                    for (std::size_t level = mesh.min_level() + 1; level <= mesh.max_level(); ++level)
                    {
                        std::vector<std::size_t> expected;
                        std::vector<std::size_t> seen;
                        for_each_entry(mesh,
                                       by_value(level),
                                       [&](const auto& s)
                                       {
                                           expected.push_back(s[1].index);
                                       });
                        for_each_entry(mesh,
                                       by_function(level),
                                       [&](const auto& s)
                                       {
                                           seen.push_back(s[1].index);
                                       });
                        EXPECT_EQ(seen, expected) << "level " << level << ", tables " << tables;
                        n_seen += seen.size();
                    }
                }
                EXPECT_GT(n_seen, 0u);
            });
    }

    // The parameters of a table are integers, enumerations or fixed-size
    // arrays of integers, of any magnitude; an xtensor expression is
    // evaluated first, and names the same table as its value.
    TEST(stencil_table, integer_parameters)
    {
        with_adapted_mesh(
            [](auto& u)
            {
                const WithEntryTables on(true);
                auto mesh        = u.mesh(); // a copy: no table yet
                const auto level = mesh.max_level();
                using mesh_id_t  = typename decltype(mesh)::mesh_id_t;

                enum class Side
                {
                    left,
                    right
                };
                auto shifted = stencil_table(
                    [](const auto& m, std::size_t l, const direction_t& by, Side side, const std::array<int, 2>& extra)
                    {
                        using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                        ++n_shifted_builds;
                        auto shift = side == Side::left ? direction_t(-by) : by;
                        shift[0] += extra[0];
                        shift[1] += extra[1];
                        return intersection(m[m_id_t::cells][l], translate(m[m_id_t::cells][l], shift));
                    },
                    cell_alone);
                auto count = [&](const auto& key)
                {
                    std::size_t n = 0;
                    for_each_entry(mesh,
                                   key,
                                   [&](const auto&)
                                   {
                                       ++n;
                                   });
                    return n;
                };
                n_shifted_builds = 0;
                const direction_t right{1, 0};
                const std::array<int, 2> none{0, 0};
                const auto n_left = count(shifted(level, right, Side::left, none));
                EXPECT_GT(n_left, 0u);
                EXPECT_EQ(count(shifted(level, direction_t(-right), Side::right, none)), n_left); // same set, another table
                EXPECT_EQ(count(shifted(level, -right, Side::right, none)), n_left);              // the expression: the table above
                EXPECT_EQ(n_shifted_builds, 2u);

                // components far beyond 16 bits: an empty set, no error
                EXPECT_EQ(count(shifted(level, direction_t{100000, -100000}, Side::right, none)), 0u);
                EXPECT_EQ(count(shifted(level, right, Side::right, std::array<int, 2>{-1, 0})), mesh[mesh_id_t::cells][level].nb_cells());
            });
    }

    // The cells of a stencil grouped in runs: same level shift, same offsets
    // along y, consecutive offsets along x, whatever their order.
    TEST(stencil_table, runs_of_a_stencil)
    {
        constexpr std::size_t N = 8;
        //                              0  1   2  3  4   5  6  7
        const std::array<std::ptrdiff_t, N> shifts{0, 0, 0, 0, 0, 0, 0, -1};
        const std::array<std::ptrdiff_t, N * 2> offsets{0,
                                                        0, // run 0, the cell
                                                        1,
                                                        0, // run 0
                                                        -1,
                                                        0, // run 0
                                                        3,
                                                        0, // run 1: a gap at x = 2
                                                        0,
                                                        1, // run 2: another row
                                                        1,
                                                        1, // run 2
                                                        1,
                                                        0, // run 0, again
                                                        0,
                                                        0}; // run 3: another level
        const auto runs = detail::stencil_runs(detail::StencilLayout<N, 2>{shifts, offsets});
        ASSERT_EQ(runs.count, 4u);
        EXPECT_EQ(runs.x_min[0], -1);
        EXPECT_EQ(runs.x_max[0], 1);
        EXPECT_EQ(runs.x_min[1], 3);
        EXPECT_EQ(runs.x_max[1], 3);
        EXPECT_EQ(runs.x_min[2], 0);
        EXPECT_EQ(runs.x_max[2], 1);
        EXPECT_EQ(shifts[runs.cell[3]], -1);
        // runs 0 and 1 are on one row, apart: they share its lookup
        const std::array<std::size_t, 4> lookup{0, 0, 2, 3};
        EXPECT_TRUE(std::equal(lookup.begin(), lookup.end(), runs.lookup.begin()));
        const std::array<std::size_t, N> run{0, 0, 0, 1, 2, 2, 0, 3};
        const std::array<std::ptrdiff_t, N> dx{1, 2, 0, 0, 0, 1, 2, 0};
        EXPECT_EQ(runs.run, run);
        EXPECT_EQ(runs.dx, dx);
    }

    // A row of a stencil table keeps one storage index per run of the
    // stencil, and the kernel still sees every cell of it.
    TEST(stencil_table, one_index_per_run)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const WithEntryTables on(true);
                                  const auto& mesh = u.mesh();
                                  using value_t    = typename std::decay_t<decltype(mesh)>::interval_t::value_t;
                                  auto offset      = [&](std::size_t level, std::ptrdiff_t x, std::ptrdiff_t y)
                                  {
                                      return memory_offset(mesh, {level, static_cast<value_t>(x), static_cast<value_t>(y)});
                                  };
                                  // the star stencil: 3 runs, the row of the cell and the rows above and below
                                  const auto star = stencil_table(
                                      [](const auto& m, std::size_t level)
                                      {
                                          using m_id_t = typename std::decay_t<decltype(m)>::mesh_id_t;
                                          return self(m[m_id_t::cells][level]);
                                      },
                                      star_stencil<2, 1>(),
                                      MissingCells::skip);
                                  const auto level = mesh.max_level();
                                  const auto key   = star(level);
                                  std::size_t n    = 0;
                                  for_each_entry(mesh,
                                                 key,
                                                 [&](const auto& s)
                                                 {
                                                     // left, center, right are next to each other in storage
                                                     EXPECT_EQ(s[0].index + 1, s[1].index);
                                                     EXPECT_EQ(s[1].index + 1, s[2].index);
                                                     EXPECT_EQ(s[1].index, offset(level, s.coords[0], s.coords[1]));
                                                     EXPECT_EQ(s[3].index, offset(level, s.coords[0], s.coords[1] - 1));
                                                     EXPECT_EQ(s[4].index, offset(level, s.coords[0], s.coords[1] + 1));
                                                     ++n;
                                                 });
                                  EXPECT_GT(n, 0u);
                                  const auto& table = mesh.entry_tables().get(key, mesh);
                                  // the run and the offset along x of the 5 cells, then 3 indices per row
                                  EXPECT_EQ(table.pool.size(), 2 * 5 + 3 * table.entries.size());
                              });
    }
}
