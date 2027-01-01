// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <vector>

// What a rank knows of the extent of a subdomain at each level, in cells: enough to tell whether
// two subdomains are close, and to cut a cell array down to what lies near a subdomain.
//
// Two ranks must decide identically whether they exchange something, or one waits for a message
// the other does not send. Every such decision is therefore taken from boxes that both ranks hold
// identically, never from the cells that one rank happens to hold of the other.
//
// In a periodic direction, a subdomain is also near the periodic images of another, its box
// translated by one period either way: the decisions and the cuts below take the periods of the
// domain (LevelPeriods) into account.
namespace samurai
{
    /// The smallest box of cells of one level that holds a subdomain, [lo, hi) in each direction.
    /// A subdomain without cells at the level has an empty box.
    struct LevelBoundingBox
    {
        std::array<long long, 3> lo{1, 1, 1};
        std::array<long long, 3> hi{0, 0, 0};

        bool empty() const
        {
            return lo[0] >= hi[0];
        }
    };

    /// The boxes of a subdomain, indexed by level.
    using LevelBoundingBoxes = std::vector<LevelBoundingBox>;

    namespace detail
    {
        /// The smallest box that holds the cells of a level cell array: empty when it has no cells.
        template <class LevelCellArray>
        LevelBoundingBox bounding_box(const LevelCellArray& lca)
        {
            LevelBoundingBox box;
            if (lca.empty())
            {
                return box;
            }
            const auto lo = lca.min_indices();
            const auto hi = lca.max_indices();
            for (std::size_t d = 0; d < LevelCellArray::dim; ++d)
            {
                box.lo[d] = lo[d];
                box.hi[d] = hi[d];
            }
            return box;
        }

        /// Whether the box a, translated by `shift` cells, is less than `margin` cells apart from the box
        /// b, in each direction: with a margin of 0, whether they share a cell. False when either is
        /// empty. Requires margin >= 0.
        template <std::size_t dim, class Shift>
        bool translated_box_is_near(const LevelBoundingBox& a, const Shift& shift, const LevelBoundingBox& b, long long margin)
        {
            assert(margin >= 0 && "translated_box_is_near: negative margin");
            if (a.empty() || b.empty())
            {
                return false;
            }
            for (std::size_t d = 0; d < dim; ++d)
            {
                const auto moved = static_cast<long long>(shift[d]);
                if (a.lo[d] + moved >= b.hi[d] + margin || b.lo[d] - margin >= a.hi[d] + moved)
                {
                    return false;
                }
            }
            return true;
        }
    }

    /// The box of each level of a cell array: the pyramid of a subdomain, or the cells of a mesh.
    template <class CellArray>
    LevelBoundingBoxes level_bounding_boxes(const CellArray& cells)
    {
        LevelBoundingBoxes boxes(CellArray::max_size + 1);
        for (std::size_t level = 0; level < boxes.size(); ++level)
        {
            boxes[level] = detail::bounding_box(cells[level]);
        }
        return boxes;
    }

    /// The period of the domain at each level, in cells of the level, in each direction: 0 in a
    /// direction that is not periodic. A periodic domain is a box: its period is its extent.
    using LevelPeriods = std::vector<std::array<long long, 3>>;

    namespace detail
    {
        /// The positions along one direction within `margin` of [lo, hi), or of its periodic images
        /// [lo - period, hi - period) and [lo + period, hi + period) when period > 0: up to three
        /// ranges [first, last), sorted, merged where they overlap or touch, so that a position is
        /// in one range at most.
        class NearRanges
        {
          public:

            NearRanges(long long lo, long long hi, long long margin, long long period)
            {
                if (period <= 0)
                {
                    m_ranges[0] = {lo - margin, hi + margin};
                    m_size      = 1;
                    return;
                }
                for (const long long shift : {-period, 0LL, period})
                {
                    const std::array<long long, 2> image{lo - margin + shift, hi + margin + shift};
                    // the ranges are translates of one another, in increasing order
                    if (m_size > 0 && image[0] <= m_ranges[m_size - 1][1])
                    {
                        m_ranges[m_size - 1][1] = image[1];
                    }
                    else
                    {
                        m_ranges[m_size++] = image;
                    }
                }
            }

            const std::array<long long, 2>* begin() const
            {
                return m_ranges.data();
            }

            const std::array<long long, 2>* end() const
            {
                return m_ranges.data() + m_size;
            }

            /// Whether [lo, hi) meets one of the ranges.
            bool meets(long long lo, long long hi) const
            {
                return std::any_of(begin(),
                                   end(),
                                   [lo, hi](const auto& range)
                                   {
                                       return range[0] < hi && lo < range[1];
                                   });
            }

          private:

            std::array<std::array<long long, 2>, 3> m_ranges{};
            std::size_t m_size = 0;
        };

        inline long long period_of(const LevelPeriods& periods, std::size_t level, std::size_t d)
        {
            return level < periods.size() ? periods[level][d] : 0;
        }

        /// Calls f(interval, yz_index) for the intervals along x of `lca` in the rows whose position
        /// along each direction d >= 1 is in the ranges near_ranges[d], in the order of the array,
        /// without descending into the other rows: along a direction d >= 1, the intervals of
        /// positions are cut to the ranges, and each position kept gives, through the offsets of the
        /// array, the intervals of direction d - 1 to visit. [first, last) are the intervals of
        /// direction d to visit, and yz_index holds the positions along the directions above d.
        ///
        /// The intervals of positions [first, last) are scanned in full: finding the first one that
        /// meets a range by bisection made clip() 12 % slower on burgers_os_2d_mpi, whose rows are
        /// nearly contiguous: the bisection only pays off on very fragmented arrays.
        template <class LevelCellArray, class Func>
        void for_each_interval_in_rows(const LevelCellArray& lca,
                                       const std::vector<NearRanges>& near_ranges,
                                       std::size_t d,
                                       std::size_t first,
                                       std::size_t last,
                                       typename LevelCellArray::coord_type& yz_index,
                                       const Func& f)
        {
            using value_t         = typename LevelCellArray::interval_t::value_t;
            const auto& intervals = lca[d];
            if (d == 0)
            {
                for (std::size_t k = first; k < last; ++k)
                {
                    f(intervals[k], yz_index);
                }
                return;
            }
            const auto& offsets = lca.offsets(d);
            for (std::size_t k = first; k < last; ++k)
            {
                const auto& position_interval = intervals[k];
                for (const auto& near_range : near_ranges[d])
                {
                    const auto start = std::max<long long>(position_interval.start, near_range[0]);
                    const auto end   = std::min<long long>(position_interval.end, near_range[1]);
                    for (long long position = start; position < end; ++position)
                    {
                        yz_index[d - 1]         = static_cast<value_t>(position);
                        const auto offset_index = static_cast<std::size_t>(position + position_interval.index);
                        for_each_interval_in_rows(lca, near_ranges, d - 1, offsets[offset_index], offsets[offset_index + 1], yz_index, f);
                    }
                }
            }
        }
    }

    /// Whether two subdomains are less than `margin` cells of `level` apart, in each direction,
    /// directly or through the periodic directions of `periods` (none when it is empty): b is near a
    /// when one of the periodic images of b is. False when either has no cells at the level.
    /// Symmetric in a and b.
    ///
    /// The images of a box are its translates by every combination of -1, 0 and 1 period along the
    /// periodic directions, so that a box is near an image of another when it is near it along each
    /// direction on its own: the test is made direction by direction.
    template <std::size_t dim>
    bool
    are_near(const LevelBoundingBoxes& a, const LevelBoundingBoxes& b, std::size_t level, long long margin, const LevelPeriods& periods = {})
    {
        assert(level < a.size() && level < b.size() && "are_near: boxes of a subdomain that were not computed");
        if (level >= a.size() || level >= b.size() || a[level].empty() || b[level].empty())
        {
            return false;
        }
        for (std::size_t d = 0; d < dim; ++d)
        {
            const detail::NearRanges near_b(b[level].lo[d], b[level].hi[d], margin, detail::period_of(periods, level, d));
            if (!near_b.meets(a[level].lo[d], a[level].hi[d]))
            {
                return false;
            }
        }
        return true;
    }

    /// The cells of `lca` within `margin` cells of `box` or of one of its periodic images, `period`
    /// giving the period of each direction (0: not periodic): the rows (directions 1 and above)
    /// within `margin` of them, and in each of them the intervals cut to the ranges within `margin`
    /// along x (see detail::NearRanges). A cell is kept once, even where the images overlap. The
    /// storage index of an interval is that of the interval it is cut from, so that index + x still
    /// locates a cell in the storage of the array that was cut. Only the rows within `margin` are
    /// descended into, through the offsets of the array: the rows far from the box cost one
    /// intersection test per interval of positions and per near range, not a visit of their cells
    /// (see detail::for_each_interval_in_rows).
    template <class LevelCellArray>
    LevelCellArray clip(const LevelCellArray& lca, const LevelBoundingBox& box, long long margin, const std::array<long long, 3>& period = {})
    {
        using interval_t          = typename LevelCellArray::interval_t;
        using value_t             = typename interval_t::value_t;
        constexpr std::size_t dim = LevelCellArray::dim;

        LevelCellArray clipped(lca.level(), lca.origin_point(), lca.scaling_factor());
        if (box.empty())
        {
            return clipped;
        }
        std::vector<detail::NearRanges> near_ranges;
        near_ranges.reserve(dim);
        for (std::size_t d = 0; d < dim; ++d)
        {
            near_ranges.emplace_back(box.lo[d], box.hi[d], margin, period[d]);
        }
        if (lca.empty())
        {
            return clipped;
        }
        // add_interval_back does not keep the storage index of an interval: it is set back below
        std::vector<typename interval_t::index_t> indices;
        typename LevelCellArray::coord_type yz_index;
        yz_index.fill(0);
        detail::for_each_interval_in_rows(
            lca,
            near_ranges,
            dim - 1,
            0,
            lca[dim - 1].size(),
            yz_index,
            [&](const auto& interval, const auto& yz)
            {
                for (const auto& near_range : near_ranges[0])
                {
                    const auto start = std::max<long long>(interval.start, near_range[0]);
                    const auto end   = std::min<long long>(interval.end, near_range[1]);
                    if (start < end)
                    {
                        clipped.add_interval_back(interval_t{static_cast<value_t>(start), static_cast<value_t>(end)}, yz);
                        indices.push_back(interval.index);
                    }
                }
            });
        // The intervals of a level cell array never touch, and the ranges along x neither: each piece
        // added is one interval of the result.
        assert(clipped[0].size() == indices.size());
        for (std::size_t k = 0; k < indices.size(); ++k)
        {
            clipped[0][k].index = indices[k];
        }
        return clipped;
    }
}
