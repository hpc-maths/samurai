// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>

#ifdef SAMURAI_WITH_OPENMP
#include <omp.h>
#endif

// Flat loops shared out between the OpenMP threads: a range of storage indices cut in blocks, one
// per thread, or the intervals along x of a cell array. Each block writes its own indices only, so
// the result does not depend on the number of threads; a reduction combines its partial results
// with an associative and commutative operation. Without OpenMP, or with one thread, a loop is run
// whole, in order.
namespace samurai::detail
{
    /// The sizes from which the multithreaded loops of the library share their work out between the
    /// threads: below them, opening a parallel region costs more than it saves. They change neither
    /// the result nor its bits. Gathered in one place, and writable so that a test can lower them.
    struct ThreadTuning
    {
        /// The number of iterations from which a flat loop is cut in blocks (for_each_block).
        std::size_t flat_block_threshold = 65536;
        /// The number of intervals from which a traversal is cut in several chunks of rows: a job gets one
        /// chunk per `row_chunk_grain` intervals, at most one per thread (see row_chunks.hpp). Also the
        /// number of intervals from which a loop on the intervals of a level is shared out.
        std::size_t row_chunk_grain = 64;
        /// The number of entries from which the entries of a table are replayed by several threads
        /// (for_each_entry_parallel).
        std::size_t parallel_replay_min_entries = 256;
        /// The number of stored cells from which the loop over the rows of a flux table is run by several threads
        /// (flux_bands.hpp): opening a parallel region is worth it from a few thousands of interfaces.
        std::size_t flux_parallel_min_cells = 8192;
        /// The bands of cells of that loop per thread: more than one so that the threads that finish early take another.
        std::size_t flux_bands_per_thread = 4;
    };

    inline ThreadTuning& thread_tuning() noexcept
    {
        static ThreadTuning tuning;
        return tuning;
    }

    /// The number of threads a parallel region opened here would have: one inside a region.
    inline int available_threads() noexcept
    {
#ifdef SAMURAI_WITH_OPENMP
        return omp_in_parallel() ? 1 : omp_get_max_threads();
#else
        return 1;
#endif
    }

    /// Calls f(first, last) on blocks that cut [0, n), one per thread, when n is at least
    /// `threshold`; f(0, n) otherwise. The blocks do not overlap: for loops that only need the
    /// storage index.
    template <class F>
    void for_each_block(std::size_t n, F&& f, std::size_t threshold)
    {
        const int threads = available_threads();
        if (threads <= 1 || n < threshold)
        {
            f(std::size_t{0}, n);
            return;
        }
        const long blocks = threads;
        const long size   = static_cast<long>(n);
#ifdef SAMURAI_WITH_OPENMP
#pragma omp parallel for schedule(static, 1)
#endif
        for (long b = 0; b < blocks; ++b)
        {
            f(static_cast<std::size_t>(size * b / blocks), static_cast<std::size_t>(size * (b + 1) / blocks));
        }
    }

    template <class F>
    void for_each_block(std::size_t n, F&& f)
    {
        for_each_block(n, static_cast<F&&>(f), thread_tuning().flat_block_threshold);
    }

    /// Sets n values from `data` to `value`.
    template <class T>
    void fill_blocks(T* data, std::size_t n, const T& value)
    {
        for_each_block(n,
                       [&](std::size_t first, std::size_t last)
                       {
                           std::fill(data + first, data + last, value);
                       });
    }

    /// Calls f(level, interval) on the intervals along x of the cells of a cell array, by several
    /// threads when a level holds enough of them: for kernels that only need the storage index of
    /// the cells.
    template <class CellArray, class F>
    void for_each_x_interval_parallel(const CellArray& cells, F&& f)
    {
        [[maybe_unused]] const bool parallel = available_threads() > 1;
        [[maybe_unused]] const auto grain    = static_cast<long>(thread_tuning().row_chunk_grain);
        for (std::size_t level = cells.min_level(); level <= cells.max_level(); ++level)
        {
            const auto& intervals = cells[level][0];
            const long n          = static_cast<long>(intervals.size());
#ifdef SAMURAI_WITH_OPENMP
#pragma omp parallel for schedule(static) if (parallel && n > grain)
#endif
            for (long k = 0; k < n; ++k)
            {
                f(level, intervals[static_cast<std::size_t>(k)]);
            }
        }
    }

    /// Reduces over the intervals along x of the cells of a cell array: visit(partial, interval)
    /// for each interval, combine(total, partial) to merge. Each thread starts its partial from
    /// a copy of `total`, so `combine` must be associative and commutative, as a maximum is:
    /// the result then does not depend on the number of threads.
    template <class CellArray, class State, class Visit, class Combine>
    void reduce_x_intervals(const CellArray& cells, State& total, Visit&& visit, Combine&& combine)
    {
        if (available_threads() <= 1)
        {
            for (std::size_t level = cells.min_level(); level <= cells.max_level(); ++level)
            {
                for (const auto& interval : cells[level][0])
                {
                    visit(total, interval);
                }
            }
            return;
        }
#ifdef SAMURAI_WITH_OPENMP
#pragma omp parallel
#endif
        {
            State partial = total;
            for (std::size_t level = cells.min_level(); level <= cells.max_level(); ++level)
            {
                const auto& intervals = cells[level][0];
                const long n          = static_cast<long>(intervals.size());
#ifdef SAMURAI_WITH_OPENMP
#pragma omp for schedule(static) nowait
#endif
                for (long k = 0; k < n; ++k)
                {
                    visit(partial, intervals[static_cast<std::size_t>(k)]);
                }
            }
#ifdef SAMURAI_WITH_OPENMP
#pragma omp critical(samurai_reduce_x_intervals)
#endif
            combine(total, partial);
        }
    }
}
