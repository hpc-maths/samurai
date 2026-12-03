// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Traversals cut by rows and run by several threads (row_chunks.hpp): the chunks of a traversal
// visit its intervals exactly once and in order, only the traversal given the chunk is cut, the tables
// recorded ahead by chunks are the sequential ones, and the adaptation and the ghost update give the
// same bits for any number of threads, as do the flux tables.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <span>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#ifdef SAMURAI_WITH_OPENMP
#include <omp.h>
#endif

#include <samurai/algorithm/update.hpp>
#include <samurai/row_chunks.hpp>

#include "entry_table_test_utils.hpp"
#include "flux_table_test_utils.hpp"

namespace samurai
{
    namespace
    {
        using test::with_adapted_field;

        template <std::size_t dim>
        using visit_t = std::array<long, dim + 2>; // start, end, then the indices of the rows

        template <std::size_t dim>
        visit_t<dim> to_visit(const auto& i, const auto& index)
        {
            visit_t<dim> v{};
            v[0] = i.start;
            v[1] = i.end;
            for (std::size_t d = 0; d < dim - 1; ++d)
            {
                v[2 + d] = index[d];
            }
            return v;
        }

        // What a traversal of `set` (a set expression or its rows) visits.
        template <std::size_t dim, class Set>
        auto visited(const Set& set)
        {
            std::vector<visit_t<dim>> out;
            set(
                [&](const auto& i, const auto& index)
                {
                    out.push_back(to_visit<dim>(i, index));
                });
            return out;
        }

        template <std::size_t dim>
        void check_chunks_cover_the_traversal()
        {
            with_adapted_field<dim>(
                false,
                [&](auto& u)
                {
                    using mesh_id_t  = typename std::remove_cvref_t<decltype(u.mesh())>::mesh_id_t;
                    const auto& mesh = u.mesh();

                    std::size_t n_checked = 0;
                    for (std::size_t level = mesh.min_level() + 1; level <= mesh.max_level(); ++level)
                    {
                        auto set   = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);
                        auto whole = visited<dim>(set);
                        EXPECT_EQ(visited<dim>(detail::rows_of(set, {})), whole) << "level " << level;
                        for (const int n : {1, 2, 3, 7, 64})
                        {
                            std::vector<visit_t<dim>> joined;
                            for (int c = 0; c < n; ++c)
                            {
                                const auto part = visited<dim>(detail::rows_of(set, {c, n}));
                                joined.insert(joined.end(), part.begin(), part.end());
                            }
                            EXPECT_EQ(joined, whole) << "level " << level << ", " << n << " chunks";
                            ++n_checked;
                        }
                        // a level cell array is cut the same way as its set expression
                        const auto& lca = mesh[mesh_id_t::cells][level];
                        std::vector<visit_t<dim>> joined;
                        for (int c = 0; c < 3; ++c)
                        {
                            const auto part = visited<dim>(detail::rows_of(lca, {c, 3}));
                            joined.insert(joined.end(), part.begin(), part.end());
                        }
                        EXPECT_EQ(joined, visited<dim>(self(lca))) << "level " << level;
                    }
                    EXPECT_GT(n_checked, 0U);
                });
        }

        TEST(row_chunks, chunks_cover_the_traversal_2d)
        {
            check_chunks_cover_the_traversal<2>();
        }

        TEST(row_chunks, chunks_cover_the_traversal_3d)
        {
            check_chunks_cover_the_traversal<3>();
        }

        // Only the traversal given the chunk is cut: a traversal made inside it is whole.
        TEST(row_chunks, nested_traversals_are_whole)
        {
            with_adapted_field<2>(false,
                                  [&](auto& u)
                                  {
                                      using mesh_id_t      = typename std::remove_cvref_t<decltype(u.mesh())>::mesh_id_t;
                                      const auto& mesh     = u.mesh();
                                      const auto level     = mesh.max_level();
                                      auto outer           = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level]);
                                      auto inner           = self(mesh[mesh_id_t::cells][level - 1]);
                                      const auto inner_all = visited<2>(inner);

                                      std::size_t n_calls = 0;
                                      detail::rows_of(outer, {1, 3})(
                                          [&](const auto&, const auto&)
                                          {
                                              ++n_calls;
                                              if (n_calls == 1)
                                              {
                                                  EXPECT_EQ(visited<2>(inner), inner_all);
                                              }
                                          });
                                      EXPECT_GT(n_calls, 0U);
                                      EXPECT_LT(n_calls, visited<2>(outer).size());
                                  });
        }

        // The levels of a kernel, each cut in chunks, visit every interval of every level once.
        TEST(row_chunks, levels_visit_every_interval_once)
        {
            with_adapted_field<2>(false,
                                  [&](auto& u)
                                  {
                                      using mesh_id_t  = typename std::remove_cvref_t<decltype(u.mesh())>::mesh_id_t;
                                      const auto& mesh = u.mesh();

                                      std::vector<std::size_t> counts(mesh.max_level() + 1, 0);
                                      detail::levels_in_row_chunks<2>(
                                          0,
                                          mesh.max_level() + 1,
                                          [&](std::size_t level, detail::RowChunk rows)
                                          {
                                              const auto n = visited<2>(detail::rows_of(mesh[mesh_id_t::all_cells][level], rows)).size();
#ifdef SAMURAI_WITH_OPENMP
#pragma omp critical(test_row_chunks_count)
#endif
                                              counts[level] += n;
                                          },
                                          [&](std::size_t level)
                                          {
                                              return mesh[mesh_id_t::all_cells][level].nb_intervals();
                                          });

                                      std::vector<std::size_t> expected(mesh.max_level() + 1, 0);
                                      for (std::size_t level = 0; level <= mesh.max_level(); ++level)
                                      {
                                          expected[level] = visited<2>(self(mesh[mesh_id_t::all_cells][level])).size();
                                      }
                                      EXPECT_EQ(counts, expected);
                                  });
        }

        // Two tables are the same, entry for entry, bit for bit.
        auto same_table = [](const auto& a, const auto& b)
        {
            return a.entries.size() == b.entries.size() && a.pool == b.pool
                && std::memcmp(a.entries.data(), b.entries.data(), a.entries.size() * sizeof(a.entries[0])) == 0;
        };

        // The chunks of rows of a row separable key, put end to end, give its table.
        TEST(row_chunks, chunks_of_a_table_give_the_table)
        {
            with_adapted_field<2>(
                false,
                [&](auto& u)
                {
                    using mesh_t                = std::remove_cvref_t<decltype(u.mesh())>;
                    const auto& mesh            = u.mesh();
                    const auto predicted_ghosts = detail::prediction_table<2, mesh_t::config_t::prediction_stencil_radius>();
                    const auto key              = predicted_ghosts(mesh.max_level());
                    using entry_t               = typename std::remove_cvref_t<decltype(key)>::entry_type;
                    const auto whole            = detail::record_entries(mesh, key);
                    ASSERT_FALSE(whole.entries.empty());
                    for (const int n : {1, 2, 5})
                    {
                        detail::EntryTable<entry_t> joined;
                        for (int c = 0; c < n; ++c)
                        {
                            detail::ChunkRecorder<entry_t> recorder{joined.entries};
                            key.produce(mesh, recorder, detail::RowChunk{c, n});
                        }
                        EXPECT_TRUE(same_table(joined, whole)) << n << " chunks";
                    }
                });
        }

#ifdef SAMURAI_WITH_OPENMP
        // Sets the number of threads for the time of a scope.
        class WithThreads
        {
          public:

            explicit WithThreads(int n)
                : m_previous(omp_get_max_threads())
            {
                omp_set_num_threads(n);
            }

            ~WithThreads()
            {
                omp_set_num_threads(m_previous);
            }

            WithThreads(const WithThreads&)            = delete;
            WithThreads& operator=(const WithThreads&) = delete;

          private:

            int m_previous;
        };

        // Everything the adaptation and the ghost update produce, as bits: the cells of the mesh,
        // then the values of the field, ghosts included.
        template <std::size_t dim>
        std::tuple<std::vector<double>, std::vector<std::array<long, 3>>> run(int threads, bool tables)
        {
            const WithThreads with(threads);
            const test::WithEntryTables with_tables(tables);
            std::tuple<std::vector<double>, std::vector<std::array<long, 3>>> out;
            // fine enough for the levels to be cut in several chunks
            with_adapted_field<dim>(
                false,
                [&](auto& u)
                {
                    update_ghost_mr(u);
                    std::get<0>(out).assign(u.data(), u.data() + u.array().size());
                    for_each_interval(u.mesh(),
                                      [&](std::size_t level, const auto& i, const auto&)
                                      {
                                          std::get<1>(out).push_back({static_cast<long>(level), i.start, i.end});
                                      });
                },
                1,
                dim == 3 ? 7 : 9);
            return out;
        }

        template <std::size_t dim>
        void check_independent_of_threads()
        {
            const auto reference = run<dim>(1, true);
            ASSERT_FALSE(std::get<0>(reference).empty());
            for (const int threads : {2, 4, 7})
            {
                for (const bool tables : {true, false})
                {
                    const auto other = run<dim>(threads, tables);
                    EXPECT_EQ(std::get<1>(other), std::get<1>(reference)) << threads << " threads";
                    ASSERT_EQ(std::get<0>(other).size(), std::get<0>(reference).size());
                    EXPECT_EQ(
                        std::memcmp(std::get<0>(other).data(), std::get<0>(reference).data(), std::get<0>(reference).size() * sizeof(double)),
                        0)
                        << threads << " threads, tables " << tables;
                }
            }
        }

        // The records of an ordered traversal, one job per level, with `threads` threads.
        template <std::size_t dim, class Mesh>
        auto ordered_records(const Mesh& mesh, int threads)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            const WithThreads with(threads);
            const auto& cells = mesh[mesh_id_t::all_cells];
            std::vector<std::vector<visit_t<dim>>> by_levels(mesh.max_level() + 1);
            detail::ordered_row_chunks<dim, visit_t<dim>>(
                mesh.max_level() + 1,
                [&](std::size_t level, detail::RowChunk rows, std::vector<visit_t<dim>>& out)
                {
                    detail::rows_of(nestedExpand(cells[level], 1), rows)(
                        [&](const auto& i, const auto& index)
                        {
                            out.push_back(to_visit<dim>(i, index));
                        });
                },
                [&](std::size_t level)
                {
                    return cells[level].nb_intervals();
                },
                detail::RowCut::by_weight,
                [&](std::size_t level, std::span<std::vector<visit_t<dim>>> parts)
                {
                    for (const auto& part : parts)
                    {
                        by_levels[level].insert(by_levels[level].end(), part.begin(), part.end());
                    }
                });
            return by_levels;
        }

        template <std::size_t dim>
        void check_ordered_records()
        {
            with_adapted_field<dim>(
                false,
                [&](auto& u)
                {
                    const auto reference = ordered_records<dim>(u.mesh(), 1);
                    ASSERT_FALSE(reference.back().empty());
                    for (const int threads : {2, 4, 7})
                    {
                        EXPECT_EQ(ordered_records<dim>(u.mesh(), threads), reference) << threads << " threads";
                    }
                },
                1,
                dim == 3 ? 7 : 9);
        }

        // A chunk that throws: the exception leaves ordered_row_chunks, and no job is finished, not
        // even those whose chunks all succeeded.
        void check_no_finish_after_a_failed_chunk(int threads)
        {
            const WithThreads with(threads);
            const std::size_t n_jobs = 3;
            std::vector<std::size_t> finished;
            auto run = [&]
            {
                detail::ordered_row_chunks<2, int>(
                    n_jobs,
                    [&](std::size_t job, detail::RowChunk rows, std::vector<int>& out)
                    {
                        // the first chunk of the first job: the one a single thread runs first
                        if (job == 0 && rows.index == 0)
                        {
                            throw std::runtime_error("chunk failed");
                        }
                        out.push_back(rows.index);
                    },
                    [&](std::size_t)
                    {
                        // enough intervals to cut each job in one chunk per thread
                        return 1000 * detail::thread_tuning().row_chunk_grain;
                    },
                    detail::RowCut::by_weight,
                    [&](std::size_t job, std::span<std::vector<int>>)
                    {
#pragma omp critical(test_finished)
                        finished.push_back(job);
                    });
            };
            EXPECT_THROW(run(), std::runtime_error) << threads << " threads";
            EXPECT_TRUE(finished.empty()) << threads << " threads";
        }

        // The ghost tables recorded ahead by several threads are the tables a sequential recording
        // gives, entry for entry, and so are the outer ghost tables of a field.
        template <std::size_t dim>
        void check_tables_recorded_ahead()
        {
            with_adapted_field<dim>(
                false,
                [&](auto& u)
                {
                    using mesh_t                 = std::remove_cvref_t<decltype(u.mesh())>;
                    constexpr std::size_t radius = mesh_t::config_t::prediction_stencil_radius;

                    // a copy of a mesh starts without tables
                    mesh_t ahead                = u.mesh();
                    mesh_t sequential           = u.mesh();
                    const auto projected_ghosts = detail::field_projection_table<dim>();
                    const auto predicted_ghosts = detail::prediction_table<dim, radius>();
                    EXPECT_FALSE(ahead.entry_tables().has(predicted_ghosts(std::size_t{1})));

                    {
                        const WithThreads with(4);
                        detail::TableRecording<mesh_t> recording(ahead);
                        detail::add_ghost_tables<dim, radius>(recording, ahead);
                        detail::add_outer_ghost_tables(recording, u);
                        recording.run();
                    }
                    const WithThreads with(1);
                    for (std::size_t level = 1; level <= ahead.max_level(); ++level)
                    {
                        const auto projection = projected_ghosts(level - 1);
                        const auto prediction = predicted_ghosts(level);
                        ASSERT_TRUE(ahead.entry_tables().has(projection)) << "level " << level;
                        ASSERT_TRUE(ahead.entry_tables().has(prediction)) << "level " << level;
                        EXPECT_FALSE(sequential.entry_tables().has(projection));
                        EXPECT_TRUE(
                            same_table(ahead.entry_tables().get(projection, ahead), sequential.entry_tables().get(projection, sequential)))
                            << "projection, level " << level;
                        EXPECT_TRUE(
                            same_table(ahead.entry_tables().get(prediction, ahead), sequential.entry_tables().get(prediction, sequential)))
                            << "prediction, level " << level;
                    }
                    // the outer ghost tables of u, recorded on `ahead`, a copy of its mesh
                    std::size_t n_outer = 0;
                    detail::for_each_outer_ghost_level(u.mesh(),
                                                       [&](std::size_t level)
                                                       {
                                                           detail::for_each_outer_ghost_step<dim>(
                                                               u.mesh(),
                                                               level,
                                                               [&](detail::OuterGhostStep step, const auto& direction)
                                                               {
                                                                   const DirectionVector<dim> dir(direction);
                                                                   auto check = [&](const auto& key)
                                                                   {
                                                                       ++n_outer;
                                                                       ASSERT_TRUE(ahead.entry_tables().has(key)) << "level " << level;
                                                                       EXPECT_TRUE(same_table(ahead.entry_tables().get(key, ahead),
                                                                                              sequential.entry_tables().get(key, sequential)))
                                                                           << "outer ghosts, level " << level;
                                                                   };
                                                                   if (step == detail::OuterGhostStep::predict_bc)
                                                                   {
                                                                       check(detail::bc_prediction_key(u, level + 1, dir));
                                                                   }
                                                                   else if (step == detail::OuterGhostStep::extrapolate_further)
                                                                   {
                                                                       for_each_further_ghost_table_key(u, level, dir, check);
                                                                   }
                                                               });
                                                       });
                    EXPECT_GT(n_outer, 0U);
                },
                1,
                dim == 3 ? 7 : 9);
        }

        // A row separable key whose recording fails on the second chunk of its rows.
        struct failing_rows
        {
            using entry_type                    = std::size_t;
            static constexpr bool row_separable = true;

            std::size_t level;

            void produce(const auto&, auto& emit) const
            {
                emit(level);
            }

            void produce(const auto&, auto& emit, detail::RowChunk rows) const
            {
                if (rows.index == 1)
                {
                    throw std::runtime_error("produce failed");
                }
                emit(level);
            }
        };

        // A recording that fails throws, and gives no table to the store: the next reads record the
        // table again instead of getting a part of it.
        void check_no_table_after_a_failed_recording()
        {
            with_adapted_field<2>(false,
                                  [&](auto& u)
                                  {
                                      using mesh_t = std::remove_cvref_t<decltype(u.mesh())>;
                                      // a copy of a mesh starts without tables
                                      mesh_t mesh = u.mesh();
                                      const failing_rows failing{mesh.max_level()};
                                      const WithThreads with(4);
                                      detail::TableRecording<mesh_t> recording(mesh);
                                      // enough intervals to cut the table in one chunk per thread
                                      recording.add(failing, 1000 * detail::thread_tuning().row_chunk_grain);
                                      EXPECT_THROW(recording.run(), std::runtime_error);
                                      EXPECT_FALSE(mesh.entry_tables().has(failing));
                                  });
        }

        // The flux tables recorded by several threads are those of one thread.
        template <std::size_t dim>
        void check_flux_rows_independent_of_threads(bool periodic)
        {
            with_adapted_field<dim>(
                periodic,
                [&](auto& u)
                {
                    using Field      = VectorField<std::remove_cvref_t<decltype(u.mesh())>, double, 2>;
                    using row_t      = detail::FluxRow<2>;
                    auto scheme      = test::make_test_scheme<Field, 2>();
                    const auto& mesh = u.mesh();
                    auto same_rows   = [](const std::vector<row_t>& a, const std::vector<row_t>& b)
                    {
                        return std::equal(a.begin(),
                                          a.end(),
                                          b.begin(),
                                          b.end(),
                                          [](const row_t& x, const row_t& y)
                                          {
                                              // the doubles bit for bit
                                              return x.len == y.len && x.stencil == y.stencil && x.cell == y.cell && x.mode == y.mode
                                                  && std::memcmp(&x.h, &y.h, sizeof(x.h)) == 0
                                                  && std::memcmp(x.factor.data(), y.factor.data(), sizeof(x.factor)) == 0;
                                          });
                    };
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        for (const bool boundary : {true, false})
                        {
                            const auto key = detail::make_flux_rows_key(d, scheme.flux_definition()[d].stencil, boundary);
                            // the table, as the entry tables record it
                            auto table = [&](int threads)
                            {
                                const WithThreads with(threads);
                                std::vector<row_t> rows;
                                auto emit = [&](const row_t& row)
                                {
                                    rows.push_back(row);
                                };
                                key.produce(mesh, emit);
                                return rows;
                            };
                            const auto reference = table(1);
                            ASSERT_FALSE(reference.empty());
                            for (const int threads : {2, 4, 7})
                            {
                                EXPECT_TRUE(same_rows(table(threads), reference))
                                    << threads << " threads, direction " << d << ", boundary " << boundary;
                            }
                        }
                    }
                },
                1,
                dim == 3 ? 7 : 9);
        }

        TEST(row_chunks, flux_rows_independent_of_threads_2d)
        {
            check_flux_rows_independent_of_threads<2>(false);
            check_flux_rows_independent_of_threads<2>(true);
        }

        TEST(row_chunks, flux_rows_independent_of_threads_3d)
        {
            check_flux_rows_independent_of_threads<3>(false);
            check_flux_rows_independent_of_threads<3>(true);
        }

        TEST(row_chunks, ordered_records_independent_of_threads_2d)
        {
            check_ordered_records<2>();
        }

        TEST(row_chunks, ordered_records_independent_of_threads_3d)
        {
            check_ordered_records<3>();
        }

        TEST(row_chunks, no_finish_after_a_failed_chunk)
        {
            for (const int threads : {1, 4})
            {
                check_no_finish_after_a_failed_chunk(threads);
            }
        }

        TEST(row_chunks, ghost_tables_recorded_ahead_2d)
        {
            check_tables_recorded_ahead<2>();
        }

        TEST(row_chunks, ghost_tables_recorded_ahead_3d)
        {
            check_tables_recorded_ahead<3>();
        }

        TEST(row_chunks, no_table_after_a_failed_recording)
        {
            check_no_table_after_a_failed_recording();
        }

        TEST(row_chunks, adaptation_and_ghosts_independent_of_threads_1d)
        {
            check_independent_of_threads<1>();
        }

        TEST(row_chunks, adaptation_and_ghosts_independent_of_threads_2d)
        {
            check_independent_of_threads<2>();
        }

        TEST(row_chunks, adaptation_and_ghosts_independent_of_threads_3d)
        {
            check_independent_of_threads<3>();
        }
#endif
    }
}
