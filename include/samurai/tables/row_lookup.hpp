// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace samurai::detail
{
    // The intervals of one row of a level cell array, for lookups at
    // increasing or close x: the last interval found is tried first.
    template <class LCA>
    class RowLookup
    {
      public:

        using value_t    = typename LCA::value_t;
        using interval_t = typename LCA::interval_t;

        // The row of `coords`, coords[0] being ignored.
        template <class Coords>
        RowLookup(const LCA& lca, const Coords& coords)
            : m_intervals(&lca[0])
        {
            m_last = lca[LCA::dim - 1].size();
            for (std::size_t d = LCA::dim - 1; d > 0; --d)
            {
                const auto& intervals = lca[d];
                const auto y          = static_cast<value_t>(coords[d]);
                const auto k          = first_ending_after(intervals, m_first, m_last, y);
                if (k == m_last || intervals[k].start > y)
                {
                    m_first = m_last = 0;
                    break;
                }
                const auto slot = static_cast<std::size_t>(intervals[k].index + y);
                m_first         = lca.offsets(d)[slot];
                m_last          = lca.offsets(d)[slot + 1];
            }
            m_hint = m_first;
        }

        // The interval of the row that contains x, nullptr when there is none.
        const interval_t* interval_of(value_t x)
        {
            const auto& intervals = *m_intervals;
            if (m_hint >= m_last || !intervals[m_hint].contains(x))
            {
                m_hint = first_ending_after(intervals, m_first, m_last, x);
                if (m_hint == m_last || intervals[m_hint].start > x)
                {
                    return nullptr;
                }
            }
            return &intervals[m_hint];
        }

      private:

        // Position of the first interval of intervals[first, last) that ends after v.
        template <class Intervals>
        static std::size_t first_ending_after(const Intervals& intervals, std::size_t first, std::size_t last, value_t v)
        {
            const auto begin = intervals.begin();
            auto it          = std::partition_point(begin + static_cast<std::ptrdiff_t>(first),
                                           begin + static_cast<std::ptrdiff_t>(last),
                                           [v](const auto& interval)
                                           {
                                               return interval.end <= v;
                                           });
            return static_cast<std::size_t>(it - begin);
        }

        const std::vector<interval_t>* m_intervals;
        std::size_t m_first = 0;
        std::size_t m_last  = 0;
        std::size_t m_hint  = 0;
    };
}
