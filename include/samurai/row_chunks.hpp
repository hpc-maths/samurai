// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <exception>
#include <span>
#include <utility>
#include <vector>

#include "subset/rows_of.hpp"
#include "thread_blocks.hpp"

// Traversals of set expressions run by several threads, each on a chunk of the rows of the same
// traversal (a row is a value of the last coordinate: y in 2D, z in 3D). Without OpenMP, or with
// one thread, everything here runs the traversals whole and in order.
//
// One traversal lasts a few tens of microseconds, less than the opening of a parallel region, and
// the levels alone carry too unequal a share of the work. So a kernel is run as one parallel region
// over all its jobs (the levels, for instance), each job cut in as many chunks of rows as its weight
// deserves.
//
// The chunk is explicit: the body of a job receives a detail::RowChunk and restricts the traversal
// it is given for with detail::rows_of(set, rows). Every other traversal is whole. Rules for the body:
// - only the traversal restricted by rows_of is cut. It must not build anything from a set that has
//   to be complete (a cell list, a level cell array).
// - it writes only the cells of the rows it traverses, or their children. Chunk bounds do not follow
//   the parity of the rows, so it never writes a parent.
// - the jobs are independent: no job reads what another one writes.
// - it does not use the other OpenMP paths of the library (Run::Parallel, the parallel loops on the
//   intervals of a mesh), which would open a nested region, and it makes no MPI call.
namespace samurai
{
    namespace detail
    {
        /// Whether a job may be cut in chunks of rows.
        enum class RowCut
        {
            whole,    ///< one chunk: the job makes several traversals, or its rows cannot be cut
            by_weight ///< one chunk per row_chunk_grain intervals of weight, at most one per thread
        };

        /// The order in which the chunks are handed out to the threads.
        enum class ChunkOrder
        {
            job_after_job, ///< job after job, chunk after chunk
            heaviest_first ///< the heaviest chunks first, for jobs of unequal weights
        };

        /// One chunk of one job: the rows `rows` of the job `job`.
        struct RowChunkTask
        {
            std::size_t job;
            RowChunk rows;
            std::size_t weight; // of the chunk
        };

        /// Cuts the jobs 0 .. n_jobs - 1, of weight(job) intervals each, in chunks of rows, at most
        /// one per thread of `threads`. In 1D there are no rows to cut: a job is one chunk.
        template <std::size_t dim, class Weight>
        std::vector<RowChunkTask> plan_row_chunks(std::size_t n_jobs, Weight&& weight, int threads, RowCut cut, ChunkOrder order)
        {
            const std::size_t grain = thread_tuning().row_chunk_grain;
            std::vector<RowChunkTask> tasks;
            for (std::size_t job = 0; job < n_jobs; ++job)
            {
                const auto w    = static_cast<std::size_t>(weight(job));
                const int count = (dim > 1 && cut == RowCut::by_weight)
                                    ? std::max(1, static_cast<int>(std::min(w / grain, static_cast<std::size_t>(threads))))
                                    : 1;
                for (int index = 0; index < count; ++index)
                {
                    tasks.push_back({
                        job,
                        {index, count},
                        w / static_cast<std::size_t>(count)
                    });
                }
            }
            if (order == ChunkOrder::heaviest_first)
            {
                std::stable_sort(tasks.begin(),
                                 tasks.end(),
                                 [](const RowChunkTask& a, const RowChunkTask& b)
                                 {
                                     return a.weight > b.weight;
                                 });
            }
            return tasks;
        }

        /// Keeps the first exception thrown in a parallel region, to throw it again after the region:
        /// an exception must not leave a region.
        class RegionError
        {
          public:

            template <class F>
            void run(F&& f) noexcept
            {
                try
                {
                    f();
                }
                catch (...)
                {
#ifdef SAMURAI_WITH_OPENMP
#pragma omp critical(samurai_region_error)
#endif
                    if (!m_error)
                    {
                        m_error = std::current_exception();
                    }
                }
            }

            /// Whether a run has thrown. Read it where no thread can still be in run(): after a barrier.
            bool failed() const noexcept
            {
                return static_cast<bool>(m_error);
            }

            void rethrow() const
            {
                if (m_error)
                {
                    std::rethrow_exception(m_error);
                }
            }

          private:

            std::exception_ptr m_error;
        };

        /// Calls f(task) for each task, then, once all the tasks are done, after(k) for k in
        /// 0 .. n_after - 1, in one parallel region, `schedule(dynamic, 1)`. An exception is thrown
        /// again after the region. If a task throws, no after(k) is called: they may rely on the
        /// results of all the tasks.
        template <class F, class After>
        void run_row_chunk_tasks(const std::vector<RowChunkTask>& tasks, F&& f, std::size_t n_after, After&& after)
        {
            const long n_tasks = static_cast<long>(tasks.size());
            const long n_last  = static_cast<long>(n_after);
            RegionError error;
#ifdef SAMURAI_WITH_OPENMP
#pragma omp parallel
#endif
            {
#ifdef SAMURAI_WITH_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (long t = 0; t < n_tasks; ++t)
                {
                    error.run(
                        [&]
                        {
                            f(tasks[static_cast<std::size_t>(t)]);
                        });
                }
                // past the barrier of the loop above, every thread reads the same value
                const long n_run = error.failed() ? 0 : n_last;
#ifdef SAMURAI_WITH_OPENMP
#pragma omp for schedule(dynamic, 1)
#endif
                for (long k = 0; k < n_run; ++k)
                {
                    error.run(
                        [&]
                        {
                            after(static_cast<std::size_t>(k));
                        });
                }
            }
            error.rethrow();
        }

        /// Calls body(level, rows) for the levels of [first, last), by several threads when it is worth it:
        /// once per chunk of rows, in one parallel region for all the levels, the finest first. `weight(level)`
        /// is the number of intervals the restricted traversal of the body visits at that level. See the rules
        /// at the top of this file; the result does not depend on the number of threads.
        template <std::size_t dim, class Body, class Weight>
        void levels_in_row_chunks(std::size_t first, std::size_t last, Body&& body, Weight&& weight)
        {
            if (last <= first)
            {
                return;
            }
            const int threads = available_threads();
            if (threads > 1)
            {
                // the finest levels first: they hold most of the work
                const auto tasks = plan_row_chunks<dim>(
                    last - first,
                    [&](std::size_t job)
                    {
                        return weight(last - 1 - job);
                    },
                    threads,
                    RowCut::by_weight,
                    ChunkOrder::job_after_job);
                if (tasks.size() > 1)
                {
                    run_row_chunk_tasks(
                        tasks,
                        [&](const RowChunkTask& task)
                        {
                            body(last - 1 - task.job, task.rows);
                        },
                        0,
                        [](std::size_t) {});
                    return;
                }
            }
            for (std::size_t level = first; level < last; ++level)
            {
                body(level, RowChunk{});
            }
        }

        /// The jobs 0 .. n_jobs - 1 of a traversal that produces records in order, by several threads when it
        /// is worth it: body(job, rows, out) pushes to `out` the records of the rows `rows` of the job, and
        /// finish(job, parts) receives the vectors of the chunks of the job, in the order of their rows: put
        /// end to end, they are the records of the whole job, whatever the number of threads. The chunks of
        /// all the jobs run in one parallel region, then the finish of each job, in the same region: finish
        /// must only write what belongs to its job. With `cut` whole, or with one thread, a job is one chunk.
        template <std::size_t dim, class Record, class Body, class Weight, class Finish>
        void ordered_row_chunks(std::size_t n_jobs, Body&& body, Weight&& weight, RowCut cut, Finish&& finish)
        {
            const int threads = available_threads();
            if (threads > 1 && n_jobs > 0)
            {
                const auto tasks = plan_row_chunks<dim>(n_jobs, weight, threads, cut, ChunkOrder::job_after_job);
                if (tasks.size() > 1)
                {
                    // the tasks of a job are contiguous and come in the order of their rows
                    std::vector<std::size_t> job_start(n_jobs + 1, tasks.size());
                    for (std::size_t t = tasks.size(); t-- > 0;)
                    {
                        job_start[tasks[t].job] = t;
                    }
                    std::vector<std::vector<Record>> parts(tasks.size());
                    run_row_chunk_tasks(
                        tasks,
                        [&](const RowChunkTask& task)
                        {
                            body(task.job, task.rows, parts[static_cast<std::size_t>(&task - tasks.data())]);
                        },
                        n_jobs,
                        [&](std::size_t job)
                        {
                            const std::size_t start = job_start[job];
                            const auto count        = static_cast<std::size_t>(tasks[start].rows.count);
                            finish(job, std::span<std::vector<Record>>(parts.data() + start, count));
                        });
                    return;
                }
            }
            for (std::size_t job = 0; job < n_jobs; ++job)
            {
                std::vector<Record> part;
                body(job, RowChunk{}, part);
                finish(job, std::span<std::vector<Record>>(&part, 1));
            }
        }
    }
}
