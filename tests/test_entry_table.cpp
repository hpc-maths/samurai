// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Entry tables (entry_table.hpp): a kernel gets the same entries, in the same
// order, from the table of the mesh and from the traversal of the set
// expression; the mesh records a table once per key and drops it when its cells
// change.

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/tables/entry_table.hpp>

#include "entry_table_test_utils.hpp"

namespace samurai
{
    namespace
    {
        using test::make_rows;
        using test::WithEntryTables;

        using test::with_adapted_field;

        //////////////////////////////////////////////////////////////////
        // Keys a user could write
        //////////////////////////////////////////////////////////////////

        // The cells of `level` whose next cell along x is also a cell.
        template <class Mesh, class Func>
        void for_each_cell_row_with_next(const Mesh& mesh, std::size_t level, Func&& f)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            xt::xtensor_fixed<int, xt::xshape<Mesh::dim>> back;
            back.fill(0);
            back[0]  = -1;
            auto set = intersection(mesh[mesh_id_t::cells][level], translate(mesh[mesh_id_t::cells][level], back));
            set(f);
        }

        struct cell_and_next
        {
            using entry_type = detail::Rows<2>;

            std::size_t level;

            void produce(const auto& mesh, auto& emit) const
            {
                for_each_cell_row_with_next(mesh,
                                            level,
                                            [&](const auto& i, const auto& index)
                                            {
                                                emit(make_rows(mesh,
                                                               i.size(),
                                                               {
                                                                   {level, i.start,     index},
                                                                   {level, i.start + 1, index}
                                                }));
                                            });
            }
        };

        // Same set expression, other entries: a struct of its own, one per cell.
        struct WeightedPair
        {
            std::size_t cell;
            std::size_t next;
            double weight;
        };

        struct weighted_cell_and_next
        {
            using entry_type = WeightedPair;

            std::size_t level;

            void produce(const auto& mesh, auto& emit) const
            {
                for_each_cell_row_with_next(mesh,
                                            level,
                                            [&](const auto& i, const auto& index)
                                            {
                                                const auto first = memory_offset(mesh, {level, i.start, index});
                                                for (std::size_t k = 0; k < i.size(); ++k)
                                                {
                                                    emit(WeightedPair{first + k, first + k + 1, 1. / static_cast<double>(k + 1)});
                                                }
                                            });
            }
        };

        // Same set expression again, with a variable number of cells per entry.
        struct CellGroup
        {
            std::size_t first_cell;
            PoolRange others;
        };

        struct grouped_cells
        {
            using entry_type = CellGroup;

            std::size_t level;

            void produce(const auto& mesh, auto& emit) const
            {
                for_each_cell_row_with_next(mesh,
                                            level,
                                            [&](const auto& i, const auto& index)
                                            {
                                                const auto first = memory_offset(mesh, {level, i.start, index});
                                                CellGroup group{first, emit.new_range()};
                                                for (std::size_t k = 1; k < i.size(); ++k)
                                                {
                                                    emit.add(group.others, first + k);
                                                }
                                                emit(group);
                                            });
            }
        };

        // Same entries as grouped_cells, but each group is emitted only once the
        // range of the next one is opened and filled.
        struct grouped_cells_emitted_late
        {
            using entry_type = CellGroup;

            std::size_t level;

            void produce(const auto& mesh, auto& emit) const
            {
                std::optional<CellGroup> pending;
                for_each_cell_row_with_next(mesh,
                                            level,
                                            [&](const auto& i, const auto& index)
                                            {
                                                const auto first = memory_offset(mesh, {level, i.start, index});
                                                CellGroup group{first, emit.new_range()};
                                                for (std::size_t k = 1; k < i.size(); ++k)
                                                {
                                                    emit.add(group.others, first + k);
                                                }
                                                if (pending)
                                                {
                                                    emit(*pending);
                                                }
                                                pending = group;
                                            });
                if (pending)
                {
                    emit(*pending);
                }
            }
        };

        // Counts the traversals of its set expression: one per table recorded,
        // or one per call without tables.
        struct counted_cells
        {
            using entry_type = detail::Rows<2>;

            std::size_t level;

            inline static std::atomic<std::size_t> traversals{0};

            void produce(const auto& mesh, auto& emit) const
            {
                ++traversals;
                cell_and_next{level}.produce(mesh, emit);
            }
        };

        // What a kernel sees, flattened.
        template <class Mesh, class Key>
        std::vector<double> seen(const Mesh& mesh, const Key& key)
        {
            std::vector<double> values;
            auto push = [&](auto v)
            {
                values.push_back(static_cast<double>(v));
            };
            using entry_t = typename Key::entry_type;
            if constexpr (std::same_as<entry_t, detail::Rows<2>>)
            {
                detail::for_each_table_entry(mesh,
                                             key,
                                             [&](const auto& rows)
                                             {
                                                 push(rows.len);
                                                 push(rows.at[0]);
                                                 push(rows.at[1]);
                                             });
            }
            else if constexpr (std::same_as<entry_t, WeightedPair>)
            {
                detail::for_each_table_entry(mesh,
                                             key,
                                             [&](const WeightedPair& pair)
                                             {
                                                 push(pair.cell);
                                                 push(pair.next);
                                                 push(pair.weight);
                                             });
            }
            else
            {
                detail::for_each_table_entry(mesh,
                                             key,
                                             [&](const CellGroup& group, std::span<const std::size_t> pool)
                                             {
                                                 push(group.first_cell);
                                                 for (const auto cell : cells_of(pool, group.others))
                                                 {
                                                     push(cell);
                                                 }
                                             });
            }
            return values;
        }

        // Returns how many values the kernel saw.
        template <class Mesh, class Key>
        std::size_t expect_same_entries(const Mesh& mesh, const Key& key)
        {
            std::vector<double> from_sets;
            {
                const WithEntryTables off(false);
                from_sets = seen(mesh, key);
            }
            const WithEntryTables on(true);
            EXPECT_EQ(seen(mesh, key), from_sets); // records the table
            EXPECT_EQ(seen(mesh, key), from_sets); // reads it
            return from_sets.size();
        }
    }

    TEST(entry_table, user_keys_same_entries_as_set_traversal)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const auto& mesh       = u.mesh();
                                  std::size_t n_rows     = 0;
                                  std::size_t n_weighted = 0;
                                  std::size_t n_grouped  = 0;
                                  std::size_t n_late     = 0;
                                  for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
                                  {
                                      n_rows += expect_same_entries(mesh, cell_and_next{level});
                                      n_weighted += expect_same_entries(mesh, weighted_cell_and_next{level});
                                      n_grouped += expect_same_entries(mesh, grouped_cells{level});
                                      n_late += expect_same_entries(mesh, grouped_cells_emitted_late{level});
                                      EXPECT_EQ(seen(mesh, grouped_cells_emitted_late{level}), seen(mesh, grouped_cells{level}));
                                  }
                                  // the comparisons above had entries to compare
                                  EXPECT_GT(n_rows, 0u);
                                  EXPECT_GT(n_weighted, 0u);
                                  EXPECT_GT(n_grouped, n_rows / 3); // some groups have cells in the pool
                                  EXPECT_EQ(n_late, n_grouped);
                              });
    }

    TEST(entry_table, one_table_per_key)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const WithEntryTables on(true);
                                  auto& mesh          = u.mesh();
                                  const auto level    = mesh.max_level();
                                  const auto expected = seen(mesh, cell_and_next{level});
                                  auto& traversals    = counted_cells::traversals;
                                  traversals          = 0;

                                  EXPECT_EQ(seen(mesh, counted_cells{level}), expected);
                                  EXPECT_EQ(seen(mesh, counted_cells{level}), expected);
                                  EXPECT_EQ(traversals, 1u); // recorded once

                                  // same key type, other member values: another table
                                  seen(mesh, counted_cells{level - 1});
                                  EXPECT_EQ(traversals, 2u);

                                  // without tables, the set expression is traversed at each call
                                  {
                                      const WithEntryTables off(false);
                                      EXPECT_EQ(seen(mesh, counted_cells{level}), expected);
                                      EXPECT_EQ(seen(mesh, counted_cells{level}), expected);
                                      EXPECT_EQ(traversals, 4u);
                                  }
                                  seen(mesh, counted_cells{level});
                                  EXPECT_EQ(traversals, 4u); // the table is still there

                                  // a copy records its own tables
                                  auto copy = mesh;
                                  EXPECT_EQ(seen(copy, counted_cells{level}), expected);
                                  seen(copy, counted_cells{level});
                                  EXPECT_EQ(traversals, 5u);

                                  // the tables follow the cells they were recorded on
                                  std::remove_cvref_t<decltype(mesh)> other;
                                  mesh.swap(other);
                                  EXPECT_EQ(seen(other, counted_cells{level}), expected);
                                  mesh.swap(other);
                                  EXPECT_EQ(seen(mesh, counted_cells{level}), expected);
                                  EXPECT_EQ(traversals, 5u);
                              });
    }

    namespace
    {
        // A key without members: its set expression depends on the mesh only.
        struct finest_cells_and_next
        {
            using entry_type = detail::Rows<2>;

            void produce(const auto& mesh, auto& emit) const
            {
                cell_and_next{mesh.max_level()}.produce(mesh, emit);
            }
        };
    }

    TEST(entry_table, key_without_members)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const auto& mesh = u.mesh();
                                  EXPECT_GT(expect_same_entries(mesh, finest_cells_and_next{}), 0u);
                                  const WithEntryTables on(true);
                                  EXPECT_EQ(seen(mesh, finest_cells_and_next{}), seen(mesh, cell_and_next{mesh.max_level()}));
                              });
    }

    // Several threads can read the tables of one mesh, recorded on first use.
    TEST(entry_table, tables_read_from_several_threads)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const auto& adapted = u.mesh();
                                  std::vector<std::vector<double>> expected;
                                  {
                                      const WithEntryTables off(false);
                                      for (std::size_t level = adapted.min_level(); level <= adapted.max_level(); ++level)
                                      {
                                          expected.push_back(seen(adapted, cell_and_next{level}));
                                          expected.push_back(seen(adapted, weighted_cell_and_next{level}));
                                      }
                                  }

                                  const WithEntryTables on(true);
                                  const auto mesh                 = adapted; // a copy: no table yet
                                  constexpr std::size_t n_threads = 8;
                                  std::array<bool, n_threads> same{};
                                  {
                                      std::vector<std::jthread> threads;
                                      for (std::size_t t = 0; t < n_threads; ++t)
                                      {
                                          threads.emplace_back(
                                              [&, t]
                                              {
                                                  bool ok = true;
                                                  for (std::size_t repeat = 0; repeat < 20; ++repeat)
                                                  {
                                                      std::size_t k = 0;
                                                      for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
                                                      {
                                                          ok = ok && seen(mesh, cell_and_next{level}) == expected[k++];
                                                          ok = ok && seen(mesh, weighted_cell_and_next{level}) == expected[k++];
                                                      }
                                                  }
                                                  same[t] = ok;
                                              });
                                      }
                                  }
                                  for (const bool ok : same)
                                  {
                                      EXPECT_TRUE(ok);
                                  }
                              });
    }

    // A mesh records its tables again after each of the three updates that
    // rebuild what the storage indices refer to, and after clear_entry_tables().
    TEST(entry_table, tables_dropped_by_the_mesh_updates)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const WithEntryTables on(true);
                                  auto mesh        = u.mesh(); // a copy: no table yet
                                  using mesh_id_t  = typename decltype(mesh)::mesh_id_t;
                                  const auto level = mesh.max_level();
                                  auto& traversals = counted_cells::traversals;
                                  traversals       = 0;
                                  seen(mesh, counted_cells{level});
                                  seen(mesh, counted_cells{level});
                                  EXPECT_EQ(traversals, 1u);
                                  mesh.update_mesh_neighbour();
                                  seen(mesh, counted_cells{level});
                                  EXPECT_EQ(traversals, 2u);
                                  mesh.update_neighbour_subdomain();
                                  seen(mesh, counted_cells{level});
                                  EXPECT_EQ(traversals, 3u);
                                  mesh.update_meshid_neighbour(mesh_id_t::cells);
                                  seen(mesh, counted_cells{level});
                                  EXPECT_EQ(traversals, 4u);
                                  mesh.clear_entry_tables(); // what a user calls after an in-place change
                                  seen(mesh, counted_cells{level});
                                  EXPECT_EQ(traversals, 5u);
                              });
    }

    // A store keeps its tables when moved or swapped, and never copies them.
    TEST(entry_table, store_copy_move_swap)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const auto& mesh = u.mesh();
                                  const counted_cells key{mesh.max_level()};
                                  auto& traversals = counted_cells::traversals;
                                  traversals       = 0;

                                  detail::EntryTableStore store;
                                  const auto* table = &store.get(key, mesh);
                                  EXPECT_EQ(&store.get(key, mesh), table);
                                  EXPECT_EQ(traversals, 1u);

                                  detail::EntryTableStore copy(store);
                                  copy.get(key, mesh);
                                  EXPECT_EQ(traversals, 2u); // the copy had no table
                                  copy = store;
                                  copy.get(key, mesh);
                                  EXPECT_EQ(traversals, 3u); // it dropped its own, and took none
                                  auto& same = store;
                                  store      = same;
                                  EXPECT_EQ(&store.get(key, mesh), table);

                                  detail::EntryTableStore moved(std::move(store));
                                  EXPECT_EQ(&moved.get(key, mesh), table);
                                  detail::EntryTableStore assigned;
                                  assigned.get(key, mesh);
                                  EXPECT_EQ(traversals, 4u);
                                  assigned = std::move(moved);
                                  EXPECT_EQ(&assigned.get(key, mesh), table);
                                  assigned.swap(assigned);
                                  auto& itself = assigned;
                                  assigned     = std::move(itself);
                                  EXPECT_EQ(&assigned.get(key, mesh), table);
                                  EXPECT_EQ(traversals, 4u);

                                  assigned.clear();
                                  assigned.get(key, mesh);
                                  EXPECT_EQ(traversals, 5u);
                              });
    }

}
