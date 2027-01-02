// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include "../../algorithm.hpp"
#include "../../field.hpp"

#ifdef SAMURAI_WITH_MPI
#include <boost/mpi.hpp>
#include <boost/mpi/collectives.hpp>

namespace samurai::load_balancing
{
    /// A cell as `rcb_partition` sees it: a point that carries a weight.
    template <std::size_t dim>
    struct RCBPoint
    {
        std::array<std::int64_t, dim> corner; ///< lowest corner of the cell, in cells of the max level
        double weight;                        ///< weight of the cell
        std::size_t index;                    ///< index of the cell in the data arrays
    };

    namespace detail
    {
        /// Points to spread over the parts [first_part, first_part + n_parts). Each rank holds some of them,
        /// next to each other in its array: points[begin, end).
        struct RCBSet
        {
            int first_part;
            int n_parts;
            double weight; ///< of the points of every rank
            std::size_t begin;
            std::size_t end;
        };

        /// Search of the plane that cuts a set: the points with corner[axis] < plane go to the first parts.
        struct RCBCut
        {
            RCBSet set;
            std::size_t axis;
            std::int64_t min; ///< lowest corner of the set along `axis`
            std::int64_t max; ///< highest one

            double goal = set.weight * (set.n_parts / 2) / set.n_parts; ///< weight wanted below the plane

            // The lowest plane with at least `goal` below it is in [low, high].
            std::int64_t low   = min + 1;
            std::int64_t high  = max + 1;
            double weight_low  = 0.;         ///< weight below the plane low - 1
            double weight_high = set.weight; ///< weight below the plane high

            // The points of this rank whose side is still unknown, and the weight of those known to be below.
            std::size_t begin   = set.begin;
            std::size_t end     = set.end;
            double weight_below = 0.;
        };

        template <std::size_t dim>
        std::size_t rcb_split(std::vector<RCBPoint<dim>>& points, std::size_t begin, std::size_t end, std::size_t axis, std::int64_t plane)
        {
            const auto first = points.begin() + static_cast<std::ptrdiff_t>(begin);
            const auto last  = points.begin() + static_cast<std::ptrdiff_t>(end);
            const auto above = std::partition(first,
                                              last,
                                              [&](const auto& point)
                                              {
                                                  return point.corner[axis] < plane;
                                              });
            return static_cast<std::size_t>(above - points.begin());
        }

        template <std::size_t dim>
        double rcb_weight(const std::vector<RCBPoint<dim>>& points, std::size_t begin, std::size_t end)
        {
            double weight = 0.;
            for (std::size_t i = begin; i < end; ++i)
            {
                weight += points[i].weight;
            }
            return weight;
        }

        /// The lowest coordinates of each set, then the opposite of its highest ones, over all the ranks: one
        /// all_reduce.
        template <std::size_t dim>
        auto
        rcb_bounding_boxes(const std::vector<RCBPoint<dim>>& points, const std::vector<RCBSet>& sets, const boost::mpi::communicator& world)
        {
            std::vector<std::int64_t> bounds(2 * dim * sets.size(), std::numeric_limits<std::int64_t>::max() / 2);
            for (std::size_t s = 0; s < sets.size(); ++s)
            {
                for (std::size_t i = sets[s].begin; i < sets[s].end; ++i)
                {
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        auto& lowest  = bounds[2 * dim * s + d];
                        auto& highest = bounds[2 * dim * s + dim + d];
                        lowest        = std::min(lowest, points[i].corner[d]);
                        highest       = std::min(highest, -points[i].corner[d]);
                    }
                }
            }
            boost::mpi::all_reduce(world,
                                   boost::mpi::inplace(bounds.data()),
                                   static_cast<int>(bounds.size()),
                                   boost::mpi::minimum<std::int64_t>());
            return bounds;
        }

        /// Bisection on the planes of all the cuts at once: one all_reduce per step.
        template <std::size_t dim>
        void rcb_find_planes(std::vector<RCBPoint<dim>>& points, std::vector<RCBCut>& cuts, const boost::mpi::communicator& world)
        {
            const auto is_open = [](const RCBCut& cut)
            {
                return cut.low < cut.high;
            };
            std::vector<std::size_t> middle(cuts.size());
            std::vector<double> local(cuts.size());
            std::vector<double> global(cuts.size());
            while (std::any_of(cuts.begin(), cuts.end(), is_open))
            {
                for (std::size_t c = 0; c < cuts.size(); ++c)
                {
                    const auto& cut = cuts[c];
                    middle[c]       = rcb_split(points, cut.begin, cut.end, cut.axis, std::midpoint(cut.low, cut.high));
                    local[c]        = cut.weight_below + rcb_weight(points, cut.begin, middle[c]);
                }
                boost::mpi::all_reduce(world, local.data(), static_cast<int>(local.size()), global.data(), std::plus<double>());
                for (std::size_t c = 0; c < cuts.size(); ++c)
                {
                    auto& cut = cuts[c];
                    if (!is_open(cut))
                    {
                        continue;
                    }
                    const auto plane = std::midpoint(cut.low, cut.high);
                    if (global[c] >= cut.goal)
                    {
                        cut.high        = plane;
                        cut.weight_high = global[c];
                        cut.end         = middle[c];
                    }
                    else
                    {
                        cut.low          = plane + 1;
                        cut.weight_low   = global[c];
                        cut.begin        = middle[c];
                        cut.weight_below = local[c];
                    }
                }
            }
        }
    }

    /**
     * Recursive coordinate bisection of the points that the ranks of `world`
     * hold: calls `assign(point, part)` once for each local point, with `part`
     * in [0, n_parts), or never when the total weight is zero. Reorders `points`.
     * See `RCB` for the algorithm and its communication.
     */
    template <std::size_t dim, class Assign>
    void rcb_partition(std::vector<RCBPoint<dim>>& points, int n_parts, const boost::mpi::communicator& world, Assign&& assign)
    {
        const double total = boost::mpi::all_reduce(world, detail::rcb_weight(points, 0, points.size()), std::plus<double>());
        if (total <= 0.)
        {
            return; // nothing to balance on
        }
        std::vector<detail::RCBSet> sets{
            {0, n_parts, total, 0, points.size()}
        };
        while (!sets.empty())
        {
            const auto bounds = detail::rcb_bounding_boxes(points, sets, world);
            std::vector<detail::RCBCut> cuts;
            for (std::size_t s = 0; s < sets.size(); ++s)
            {
                const auto& set   = sets[s];
                const auto lowest = [&](std::size_t d)
                {
                    return bounds[2 * dim * s + d];
                };
                const auto highest = [&](std::size_t d)
                {
                    return -bounds[2 * dim * s + dim + d];
                };
                std::size_t axis = 0;
                for (std::size_t d = 1; d < dim; ++d)
                {
                    if (highest(d) - lowest(d) > highest(axis) - lowest(axis))
                    {
                        axis = d;
                    }
                }
                // No point at all leaves highest < lowest; two cells never share their corner.
                if (set.n_parts > 1 && lowest(axis) < highest(axis))
                {
                    cuts.push_back({set, axis, lowest(axis), highest(axis)});
                    continue;
                }
                for (std::size_t i = set.begin; i < set.end; ++i)
                {
                    assign(points[i], set.first_part);
                }
            }

            detail::rcb_find_planes(points, cuts, world);

            sets.clear();
            for (const auto& cut : cuts)
            {
                // The plane just before may be closer to the goal. Both sides keep at least one point.
                const bool before = cut.low > cut.max || (cut.low > cut.min + 1 && cut.goal - cut.weight_low < cut.weight_high - cut.goal);
                const double weight = before ? cut.weight_low : cut.weight_high;
                const auto& set     = cut.set;
                const int n_first   = set.n_parts / 2;
                const auto middle   = detail::rcb_split(points, set.begin, set.end, cut.axis, before ? cut.low - 1 : cut.low);
                sets.push_back({set.first_part, n_first, weight, set.begin, middle});
                sets.push_back({set.first_part + n_first, set.n_parts - n_first, set.weight - weight, middle, set.end});
            }
        }
    }

    /**
     * Recursive coordinate bisection: cuts the cells in two halves with a plane,
     * then each half in two, until there is one part per rank.
     *
     * 1. Every cell is a point, its lowest corner, that carries its weight: a
     *    plane never splits a cell, and a coarse cell that crosses it stays below.
     * 2. The plane is normal to the longest side of the bounding box of the
     *    points. For P ranks, the first P / 2 ranks (rounded down) get the
     *    cells below the plane, which should weigh (P / 2) / P of the total.
     * 3. A bisection on the position of the plane finds the one whose weight is
     *    the closest to this goal.
     *
     * Guarantees:
     *
     * - each part is the set of the cells whose lowest corner lies in a box. This
     *   usually leaves fewer faces between the subdomains than the segments of a
     *   curve, in total: a single rank can have more of them;
     * - each cut misses its goal by at most half the weight of the cells whose
     *   corner lies on one plane. The balance is thus coarser than that of `SFC`,
     *   whose error is one cell, and improves with the number of cells per rank;
     * - a rank is left without a cell only when there are fewer cells than ranks,
     *   or when a few cells carry most of the weight;
     * - the result depends neither on the initial decomposition nor on the last
     *   partition: a second call moves nothing. With weights whose sums are not
     *   exact in double, this holds up to rounding in the sums;
     * - the coordinates have no range to fit in, unlike the keys of `SFC`.
     *
     * Communication: all the cuts of one depth of the recursion share their
     * collectives, and there are ceil(log2(P)) depths. Each depth takes one
     * all_reduce for the bounding boxes, then one all_reduce of at most P / 2
     * doubles per step of the bisection, whose number of steps is the log2 of the
     * longest side cut, in cells of the max level. Besides its own cells, a
     * rank stores O(P) numbers, whatever the max level.
     */
    class RCB
    {
      public:

        /// The cuts read the cells of this rank only.
        static constexpr bool supports_neighbour_halos = true;

        /// Returns `"rcb"`.
        std::string name() const
        {
            return "rcb";
        }

        /**
         * Returns the destination rank of each cell. Every cell stays on its
         * rank when the total weight is zero.
         * @note MPI: collective; see the description of the class for the
         *       communication.
         */
        template <class Mesh, class Weight>
        auto partition(Mesh& mesh, const Weight& weight) const
        {
            static constexpr std::size_t dim = Mesh::dim;
            using mesh_id_t                  = typename Mesh::mesh_id_t;

            boost::mpi::communicator world;
            auto flags = make_scalar_field<int>("lb_flags", mesh);
            flags.fill(world.rank());

            std::vector<RCBPoint<dim>> points;
            points.reserve(mesh.nb_cells(mesh_id_t::cells));
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](const auto& cell)
                          {
                              RCBPoint<dim> point{{}, weight(cell), static_cast<std::size_t>(cell.index)};
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  point.corner[d] = static_cast<std::int64_t>(cell.indices[d]) << (mesh.max_level() - cell.level);
                              }
                              points.push_back(point);
                          });
            rcb_partition(points,
                          world.size(),
                          world,
                          [&](const auto& point, int rank)
                          {
                              flags[point.index] = rank;
                          });
            return flags;
        }
    };
}
#endif
