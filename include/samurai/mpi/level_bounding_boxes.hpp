// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <vector>

#include "../algorithm.hpp"

// What a rank knows of the extent of a subdomain at each level, in cells: enough to tell whether
// two subdomains are close, and to cut a cell array down to what lies near a subdomain.
//
// Two ranks must decide identically whether they exchange something, or one waits for a message
// the other does not send. Every such decision is therefore taken from boxes that both ranks hold
// identically, never from the cells that one rank happens to hold of the other.
//
// The boxes ignore periodicity: a direction that is periodic disables the exchanges restricted to
// the neighbourhood (see Mesh_base::neighbourhood_scope()).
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

    /// The box of each level of a pyramid of cell arrays (the pyramid of a subdomain).
    template <class CellArray>
    LevelBoundingBoxes level_bounding_boxes(const CellArray& pyramid)
    {
        LevelBoundingBoxes boxes(CellArray::max_size + 1);
        for (std::size_t level = 0; level < boxes.size(); ++level)
        {
            if (pyramid[level].empty())
            {
                continue;
            }
            const auto lo = pyramid[level].min_indices();
            const auto hi = pyramid[level].max_indices();
            for (std::size_t d = 0; d < CellArray::dim; ++d)
            {
                boxes[level].lo[d] = lo[d];
                boxes[level].hi[d] = hi[d];
            }
        }
        return boxes;
    }

    /// Whether two subdomains are less than `margin` cells of `level` apart, in each direction.
    /// False when either has no cells at the level. Symmetric in a and b.
    template <std::size_t dim>
    bool are_near(const LevelBoundingBoxes& a, const LevelBoundingBoxes& b, std::size_t level, long long margin)
    {
        assert(level < a.size() && level < b.size() && "are_near: boxes of a subdomain that were not computed");
        if (level >= a.size() || level >= b.size() || a[level].empty() || b[level].empty())
        {
            return false;
        }
        for (std::size_t d = 0; d < dim; ++d)
        {
            if (a[level].lo[d] - margin >= b[level].hi[d] || b[level].lo[d] - margin >= a[level].hi[d])
            {
                return false;
            }
        }
        return true;
    }

    /// The cells of `lca` within `margin` cells of `box`: the rows (directions 1 and above) within
    /// `margin` of it, and in each of them the intervals cut to [lo - margin, hi + margin). The
    /// storage index of an interval is that of the interval it is cut from, so that index + x
    /// still locates a cell in the storage of the array that was cut.
    template <class LevelCellArray>
    LevelCellArray clip(const LevelCellArray& lca, const LevelBoundingBox& box, long long margin)
    {
        using interval_t = typename LevelCellArray::interval_t;
        using value_t    = typename interval_t::value_t;

        LevelCellArray clipped(lca.level(), lca.origin_point(), lca.scaling_factor());
        if (box.empty())
        {
            return clipped;
        }
        // add_interval_back does not keep the storage index of an interval: it is set back below
        std::vector<typename interval_t::index_t> indices;
        for_each_interval(lca,
                          [&](std::size_t, const auto& interval, const auto& index)
                          {
                              for (std::size_t d = 1; d < LevelCellArray::dim; ++d)
                              {
                                  if (index[d - 1] < box.lo[d] - margin || index[d - 1] >= box.hi[d] + margin)
                                  {
                                      return;
                                  }
                              }
                              const auto start = std::max<long long>(interval.start, box.lo[0] - margin);
                              const auto end   = std::min<long long>(interval.end, box.hi[0] + margin);
                              if (start < end)
                              {
                                  clipped.add_interval_back(interval_t{static_cast<value_t>(start), static_cast<value_t>(end)}, index);
                                  indices.push_back(interval.index);
                              }
                          });
        // The intervals of a level cell array never touch, and cutting them does not make them: each
        // one added is one interval of the result.
        assert(clipped[0].size() == indices.size());
        for (std::size_t k = 0; k < indices.size(); ++k)
        {
            clipped[0][k].index = indices[k];
        }
        return clipped;
    }
}
