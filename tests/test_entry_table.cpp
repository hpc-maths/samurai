// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Entry tables (entry_table.hpp): a kernel gets the same entries, in the same
// order, from the table of the mesh and from the traversal of the set
// expression; the mesh records a table once per key and drops it when its cells
// change (the ghosts it fills are compared in test_entry_table_ghosts.cpp).

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstring>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm/update.hpp>
#include <samurai/bc.hpp>
#include <samurai/domain_builder.hpp>
#include <samurai/entry_table.hpp>
#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>
#include <samurai/static_dispatch.hpp>

namespace samurai
{
    namespace
    {
        // Sets entry_tables_enabled() for the time of a scope.
        class WithEntryTables
        {
          public:

            explicit WithEntryTables(bool enabled)
                : m_previous(entry_tables_enabled())
            {
                entry_tables_enabled() = enabled;
            }

            ~WithEntryTables()
            {
                entry_tables_enabled() = m_previous;
            }

            WithEntryTables(const WithEntryTables&)            = delete;
            WithEntryTables& operator=(const WithEntryTables&) = delete;

          private:

            bool m_previous;
        };

        // Every stored value, ghosts included, set to a value that differs from
        // one storage slot to the next.
        template <class Field>
        void fill_all(Field& f, double seed)
        {
            auto* data       = f.data();
            const auto count = f.array().size();
            for (std::size_t k = 0; k < count; ++k)
            {
                data[k] = std::sin(seed + 0.37 * static_cast<double>(k));
            }
        }

        template <class Field>
        bool same_bits(const Field& a, const Field& b)
        {
            return std::memcmp(a.data(), b.data(), a.array().size() * sizeof(*a.data())) == 0;
        }

        // A field adapted around a blob, so that every level has ghosts.
        template <std::size_t dim, class Func>
        void with_adapted_field(bool periodic, Func&& f)
        {
            const std::size_t max_level = dim == 3 ? 5 : 7;
            auto config = mesh_config<dim>().min_level(2).max_level(max_level).max_stencil_radius(1).periodic(periodic).disable_minimal_ghost_width();
            auto mesh = mra::make_mesh(Box<double, dim>(xt::zeros<double>({dim}), xt::ones<double>({dim})), config);

            auto u = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              double r2 = 0;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  r2 += (cell.center(d) - 0.4) * (cell.center(d) - 0.4);
                              }
                              u[cell] = std::tanh(50 * (std::sqrt(r2) - 0.2));
                          });
            if (!periodic)
            {
                make_bc<Dirichlet<1>>(u, 0.);
            }
            make_MRAdapt(u)(mra_config().epsilon(1e-3));
            f(u);
        }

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
                                                emit(detail::make_rows(mesh,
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
            detail::PoolRange others;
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
                                                 for (const auto cell : detail::cells_of(pool, group.others))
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

    // Two threads can update the ghosts of two fields that share a mesh, while
    // the tables of the mesh are recorded.
    TEST(entry_table, ghosts_of_fields_sharing_a_mesh_updated_from_two_threads)
    {
        static constexpr std::size_t dim = 2;
        const WithEntryTables on(true);
        // A new mesh each time: it has no table yet.
        const auto make_mesh = []
        {
            auto config = mesh_config<dim>().min_level(2).max_level(6).disable_args_parse();
            return mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        };
        const auto make_fields = [](const auto& mesh)
        {
            auto a = make_scalar_field<double>("a", mesh);
            auto b = make_vector_field<double, 2>("b", mesh);
            make_bc<Dirichlet<1>>(a, 0.);
            make_bc<Neumann<1>>(b, 0., 0.);
            fill_all(a, 0.1);
            fill_all(b, 0.7);
            return std::make_pair(std::move(a), std::move(b));
        };

        auto sequential_mesh          = make_mesh();
        auto [a_expected, b_expected] = make_fields(sequential_mesh);
        update_ghost_mr(a_expected);
        update_ghost_mr(b_expected);

        for (std::size_t repeat = 0; repeat < 10; ++repeat)
        {
            auto mesh   = make_mesh();
            auto [a, b] = make_fields(mesh);
            {
                std::jthread with_a(
                    [&a]
                    {
                        update_ghost_mr(a);
                    });
                std::jthread with_b(
                    [&b]
                    {
                        update_ghost_mr(b);
                    });
            }
            EXPECT_TRUE(same_bits(a, a_expected));
            EXPECT_TRUE(same_bits(b, b_expected));
        }
    }

    // The keys where there is nothing to emit.
    TEST(entry_table, keys_with_nothing_to_emit)
    {
        static constexpr std::size_t dim = 2;
        auto config                      = mesh_config<dim>().min_level(3).max_level(3).max_stencil_radius(2);
        const auto mesh                  = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
        const DirectionVector<dim> diagonal{1, 1};
        const DirectionVector<dim> cartesian{1, 0};

        // no corner ghost below the level 0: the field is left as it is
        auto u = make_scalar_field<double>("u", mesh, 1.);
        fill_all(u, 0.4);
        const auto before = u;
        project_corner_below(0, diagonal, u);
        EXPECT_TRUE(same_bits(u, before));

        // a cartesian direction has no off-diagonal ghost
        std::size_t n_offsets = 0;
        detail::for_each_off_diagonal_offset<dim>(cartesian,
                                                  2,
                                                  [&](int, const auto&)
                                                  {
                                                      ++n_offsets;
                                                  });
        EXPECT_EQ(n_offsets, 0u);
        detail::for_each_off_diagonal_offset<dim>(diagonal,
                                                  2,
                                                  [&](int, const auto&)
                                                  {
                                                      ++n_offsets;
                                                  });
        EXPECT_EQ(n_offsets, 2u); // one per layer
    }

    // The NaN checks of project_bc and predict_bc name a cell by its level and
    // its coordinates, found back from its storage index.
    TEST(entry_table, cell_described_from_its_storage_index)
    {
        with_adapted_field<2>(
            false,
            [](auto& u)
            {
                const auto& mesh    = u.mesh();
                std::size_t n_cells = 0;
                for_each_cell(mesh,
                              [&](const auto& cell)
                              {
                                  if (n_cells++ % 97 != 0)
                                  {
                                      return;
                                  }
                                  std::ostringstream expected;
                                  expected << "storage index " << cell.index << " (level " << cell.level << ", i = " << cell.indices[0]
                                           << ", index = {" << cell.indices[1] << "})";
                                  EXPECT_EQ(detail::describe_cell(mesh, static_cast<std::size_t>(cell.index)), expected.str());
                              });
                EXPECT_GT(n_cells, 97u);
                // an index that is no cell of the mesh
                EXPECT_EQ(detail::describe_cell(mesh, u.array().size() + 1), "storage index " + std::to_string(u.array().size() + 1));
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

    // project_bc(level, field) fills the layers update_outer_ghosts projects.
    TEST(entry_table, project_bc_on_all_directions)
    {
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  const auto& mesh = u.mesh();
                                  auto by_level    = u;
                                  auto by_layer    = u;
                                  for (std::size_t level = mesh.max_level(); level-- > mesh.min_level() - 1;)
                                  {
                                      project_bc(level, by_level);
                                      for_each_cartesian_direction<2>(
                                          [&](const auto& direction)
                                          {
                                              project_bc(level, direction, 1, by_layer);
                                          });
                                  }
                                  EXPECT_TRUE(same_bits(by_level, by_layer));
                              });
    }

    // update_ghost_mr updates each field on the tables of its own mesh: fields
    // on different meshes, updated together, hold the values of separate updates.
    TEST(entry_table, fields_on_different_meshes)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "the subdomain exchange of update_ghost_mr follows the mesh of its first field";
#endif
        with_adapted_field<2>(false,
                              [](auto& u)
                              {
                                  auto config     = mesh_config<2>().min_level(2).max_level(5).max_stencil_radius(2).disable_args_parse();
                                  auto other_mesh = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), config);
                                  auto v          = make_vector_field<double, 2>("v", other_mesh);
                                  make_bc<Neumann<1>>(v, 0., 0.);
                                  fill_all(u, 0.2);
                                  fill_all(v, 0.6);
                                  auto u_alone = u;
                                  auto v_alone = v;
                                  update_ghost_mr(u_alone);
                                  update_ghost_mr(v_alone);
                                  update_ghost_mr(u, v);
                                  EXPECT_TRUE(same_bits(u, u_alone));
                                  EXPECT_TRUE(same_bits(v, v_alone));
                              });
    }

#ifdef SAMURAI_CHECK_NAN
    // A NaN read by the polynomial extrapolation of the ghosts beyond those the
    // B.C. fills stops the run.
    TEST(entry_table, nan_read_by_polynomial_extrapolation_stops)
    {
#ifdef SAMURAI_WITH_MPI
        GTEST_SKIP() << "death test";
#endif
        GTEST_FLAG_SET(death_test_style, "threadsafe");
        for (const bool tables : {true, false})
        {
            EXPECT_EXIT(
                {
                    const WithEntryTables with(tables);
                    static constexpr std::size_t dim = 2;
                    const std::size_t level          = 3;
                    auto config = mesh_config<dim>().min_level(level).max_level(level).max_stencil_radius(2).disable_args_parse();
                    auto mesh   = mra::make_mesh(Box<double, dim>({0., 0.}, {1., 1.}), config);
                    auto u      = make_scalar_field<double>("u", mesh);
                    make_bc<Neumann<1>>(u, 0.);
                    fill_all(u, 0.3);
                    u.data()[memory_offset(mesh, {level, 6, 3})] = std::nan("");
                    update_ghost_mr(u);
                    std::exit(0);
                },
                testing::ExitedWithCode(1),
                "NaN found in the cell of .* during the polynomial extrapolation into the ghost of")
                << "with tables: " << tables;
        }
    }
#endif
}
