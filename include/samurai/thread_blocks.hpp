// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>

#ifdef SAMURAI_WITH_OPENMP
#include <omp.h>
#endif

// Flat loops shared out between the OpenMP threads: a range of storage indices cut in blocks, one
// per thread. Each block writes its own indices only, so the result does not depend on the number
// of threads. Without OpenMP, or with one thread, a loop is run whole, in order.
namespace samurai::detail
{
    /// The sizes from which the multithreaded loops of the library share their work out between the
    /// threads: below them, opening a parallel region costs more than it saves. They change neither
    /// the result nor its bits. Gathered in one place, and writable so that a test can lower them.
    struct ThreadTuning
    {
        /// The number of iterations from which a flat loop is cut in blocks (for_each_block).
        std::size_t flat_block_threshold = 65536;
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
}
