// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Traversals cut by rows and run by several threads (row_chunks.hpp): the chunks of a traversal
// visit its intervals exactly once and in order, only the traversal given the chunk is cut, and the
// adaptation and the ghost update give the same bits for any number of threads.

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
