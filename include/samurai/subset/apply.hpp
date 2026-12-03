// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <limits>
#include <utility>

#include "set_base.hpp"

namespace samurai
{
    namespace detail
    {
        template <class Set, class Func, std::size_t d>
        void apply_rec(const SetBase<Set>& set,
                       Func&& func,
                       typename SetBase<Set>::yz_index_t& yz_index,
                       std::integral_constant<std::size_t, d> d_ic,
                       typename SetBase<Set>::Workspace& workspace)
        {
            using traverser_t        = typename Set::template traverser_t<d>;
            using current_interval_t = typename traverser_t::current_interval_t;
            using interval_t         = typename traverser_t::interval_t;

            set.init_workspace(1, d_ic, workspace);

            interval_t last_interval{-std::numeric_limits<typename interval_t::value_t>::max(),
                                     -std::numeric_limits<typename interval_t::value_t>::max() + 1};

            for (traverser_t traverser = set.get_traverser(yz_index, d_ic, workspace); !traverser.is_empty(); traverser.next_interval())
            {
                current_interval_t interval = traverser.current_interval();

                assert(last_interval < interval);

                if constexpr (d == 0)
                {
                    func(interval, yz_index);
                }
                else
                {
                    for (yz_index[d - 1] = interval.start; yz_index[d - 1] != interval.end; ++yz_index[d - 1])
                    {
                        apply_rec(set, std::forward<Func>(func), yz_index, std::integral_constant<std::size_t, d - 1>{}, workspace);
                    }
                }
            }
        }

        // A share of the rows of a traversal: the chunk `index` out of `count`. A row is a value of
        // the last coordinate (y in 2D, z in 3D). The default, one chunk, is the whole traversal.
        struct RowChunk
        {
            int index = 0;
            int count = 1;
        };

        // The traversal of the rows of `chunk` only. The traversers only move forward and carry
        // their position across dimensions in the workspace, so the rows are reached by walking the
        // last dimension from its beginning, with a fresh workspace each time: a first walk counts
        // the rows, a second one restarts from the beginning and visits those of the chunk, in
        // increasing order. Each row is then traversed as usual.
        template <class Set, class Func>
        void apply_row_chunk(const SetBase<Set>& set, Func&& func, typename SetBase<Set>::yz_index_t& yz_index, const RowChunk chunk)
        {
            constexpr std::size_t d = Set::dim - 1;
            using traverser_t       = typename Set::template traverser_t<d>;
            using Workspace         = typename Set::Workspace;
            const std::integral_constant<std::size_t, d> d_ic{};

            long n_rows = 0;
            {
                Workspace workspace;
                set.init_workspace(1, d_ic, workspace);
                for (traverser_t traverser = set.get_traverser(yz_index, d_ic, workspace); !traverser.is_empty(); traverser.next_interval())
                {
                    const auto interval = traverser.current_interval();
                    n_rows += static_cast<long>(interval.end - interval.start);
                }
            }
            const long first = n_rows * chunk.index / chunk.count;
            const long last  = n_rows * (chunk.index + 1) / chunk.count;
            if (first == last)
            {
                return;
            }

            Workspace workspace;
            set.init_workspace(1, d_ic, workspace);
            long rows_before = 0; // the rows of the intervals already traversed
            for (traverser_t traverser = set.get_traverser(yz_index, d_ic, workspace); !traverser.is_empty() && rows_before < last;
                 traverser.next_interval())
            {
                const auto interval = traverser.current_interval();
                const long size     = static_cast<long>(interval.end - interval.start);
                const long lo       = std::max(first - rows_before, 0L);
                const long hi       = std::min(last - rows_before, size);
                for (long r = lo; r < hi; ++r)
                {
                    yz_index[d - 1] = interval.start + static_cast<decltype(interval.start)>(r);
                    apply_rec(set, std::forward<Func>(func), yz_index, std::integral_constant<std::size_t, d - 1>{}, workspace);
                }
                rows_before += size;
            }
        }
    }

    /// Calls func(interval, index) on the intervals of a set expression, in the order of its traversal.
    template <class Set, class Func>
    void apply(const SetBase<Set>& set, Func&& func)
    {
        using Workspace  = typename Set::Workspace;
        using yz_index_t = typename Set::yz_index_t;

        constexpr std::size_t dim = Set::dim;

        yz_index_t yz_index;
        yz_index.fill(0); // to prevent -Wmaybe-uninitialized

        if (set.exist())
        {
            Workspace workspace;
            detail::apply_rec(set, std::forward<Func>(func), yz_index, std::integral_constant<std::size_t, dim - 1>{}, workspace);
        }
    }

    namespace detail
    {
        /// Same as apply, on the rows of `rows` only, in the order of the traversal: the chunks
        /// 0 .. count - 1 put end to end visit what apply visits. The traversals that func makes are
        /// complete. In 1D there are no rows to cut: the traversal is whole.
        template <class Set, class Func>
        void apply_rows(const SetBase<Set>& set, const RowChunk rows, Func&& func)
        {
            if constexpr (Set::dim > 1)
            {
                if (rows.count > 1)
                {
                    if (set.exist())
                    {
                        typename Set::yz_index_t yz_index;
                        yz_index.fill(0); // to prevent -Wmaybe-uninitialized
                        apply_row_chunk(set, std::forward<Func>(func), yz_index, rows);
                    }
                    return;
                }
            }
            apply(set, std::forward<Func>(func));
        }
    }
}
