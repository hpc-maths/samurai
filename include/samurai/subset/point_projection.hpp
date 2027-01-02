// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <deque>
#include <tuple>
#include <utility>

#include "../list_of_intervals.hpp"
#include "../samurai_config.hpp"
#include "lca_view.hpp"
#include "set_base.hpp"
#include "traversers/loi_traverser.hpp"

namespace samurai
{
    /**
     * @brief Point set projection: brings a set of points to another level.
     *
     * The integer coordinates of the set are read as points, not cells: at
     * level l, index k is the point k * 2^-l, so the point k at level l is the
     * point 2k at level l + 1. This changes how a level change is computed
     * compared with the set projection of `.on(level)`, which works on cells.
     *
     * - Towards a coarser level, only the points that coincide with a coarse
     *   point are kept (indices that are multiples of 2^shift in every
     *   direction), and their indices are divided by 2^shift.
     * - Towards a finer level, the result holds every fine point whose coarse
     *   interpolation corners all belong to the set. Along x, [a, b) becomes
     *   [a * 2^shift, (b - 1) * 2^shift + 1); a fine row lying between two
     *   coarse rows keeps the x range present on both.
     *
     * Coarsening a refined set gives the set back. Refining a coarsened set
     * gives neither a subset nor a superset of the original one in general.
     */
    template <class Set>
    class PointProjection;

    namespace detail
    {
        template <class Set, typename Seq>
        struct PointProjectionWork;

        template <class Set, std::size_t... ds>
        struct PointProjectionWork<Set, std::index_sequence<ds...>>
        {
            template <std::size_t d>
            using list_t = FlatListOfIntervals<typename Set::template traverser_t<d>::value_t>;

            using Type = std::tuple<list_t<ds>...>;
        };

        template <class Set, typename Seq>
        struct PointProjectionRows;

        template <class Set, std::size_t... ds>
        struct PointProjectionRows<Set, std::index_sequence<ds...>>
        {
            template <std::size_t d>
            using list_t = FlatListOfIntervals<typename Set::template traverser_t<d>::value_t>;

            using Type = std::tuple<std::deque<list_t<ds>>...>;
        };
    } // namespace detail

    template <class Set>
    struct is_point_set<PointProjection<Set>> : std::true_type
    {
    };

    template <class Set>
    struct SetTraits<PointProjection<Set>>
    {
        static_assert(IsSet<Set>::value);

        template <std::size_t d>
        using list_t = FlatListOfIntervals<typename Set::template traverser_t<d>::value_t>;

        template <std::size_t d>
        using traverser_t = LOITraverser<typename Set::template traverser_t<d>::value_t>;

        struct Workspace
        {
            // Output lists, per direction and per traverser: the traversers
            // of direction d stay alive while the inner directions are
            // traversed, and a parent such as an expansion requests several of
            // them at once (one per neighbouring row). std::deque keeps the
            // lists in place when it grows.
            typename detail::PointProjectionRows<Set, std::make_index_sequence<Set::dim>>::Type rows;
            std::array<std::size_t, Set::dim> next_row{};
            // scratch lists for the intersection of neighbouring coarse rows
            typename detail::PointProjectionWork<Set, std::make_index_sequence<Set::dim>>::Type scratch_row;
            typename detail::PointProjectionWork<Set, std::make_index_sequence<Set::dim>>::Type scratch_acc;
            typename Set::Workspace child_workspace;
        };

        static constexpr std::size_t dim()
        {
            return Set::dim;
        }
    };

    template <class Set>
    class PointProjection : public SetBase<PointProjection<Set>>
    {
        using Self = PointProjection<Set>;

      public:

        SAMURAI_SET_TYPEDEFS

        PointProjection(const Set& set, const std::size_t level)
            : m_set(set)
            , m_level(level)
            , m_coarsen(level <= set.level())
            , m_shift(static_cast<value_t>(m_coarsen ? set.level() - level : level - set.level()))
        {
        }

        SAMURAI_INLINE std::size_t level_impl() const
        {
            return m_level;
        }

        SAMURAI_INLINE bool exist_impl() const
        {
            return m_set.exist();
        }

        SAMURAI_INLINE bool empty_impl() const
        {
            // coarsening may drop every point of a non-empty set
            return m_set.empty() || Base::empty_default_impl();
        }

        template <std::size_t d>
        SAMURAI_INLINE void
        init_workspace_impl(const std::size_t n_traversers, std::integral_constant<std::size_t, d>, Workspace& workspace) const
        {
            auto& rows = std::get<d>(workspace.rows);
            if (rows.size() < n_traversers)
            {
                rows.resize(n_traversers);
            }
            workspace.next_row[d] = 0;
        }

        template <std::size_t d>
        SAMURAI_INLINE traverser_t<d>
        get_traverser_impl(const yz_index_t& index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace) const
        {
            // each traverser of the current batch gets its own list
            auto& all_rows = std::get<d>(workspace.rows);
            if (workspace.next_row[d] == all_rows.size())
            {
                all_rows.emplace_back();
            }
            auto& rows = all_rows[workspace.next_row[d]++];
            rows.clear();

            if (m_coarsen)
            {
                coarsen_row(index, d_ic, workspace, rows);
            }
            else
            {
                refine_row(index, d_ic, workspace, rows);
            }

            return traverser_t<d>(rows.cbegin(), rows.cend());
        }

        template <std::size_t d>
        SAMURAI_INLINE traverser_t<d>
        get_traverser_unordered_impl(const yz_index_t& index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace) const
        {
            return get_traverser_impl(index, d_ic, workspace);
        }

      private:

        template <std::size_t d, class List>
        void
        collect_child_row(const yz_index_t& child_index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace, List& out) const
        {
            out.clear();
            m_set.init_workspace(1, d_ic, workspace.child_workspace);
            for (auto traverser = m_set.get_traverser(child_index, d_ic, workspace.child_workspace); !traverser.is_empty();
                 traverser.next_interval())
            {
                const auto& interval = traverser.current_interval();
                out.add_interval({interval.start, interval.end});
            }
        }

        template <std::size_t d, class List>
        void coarsen_row(const yz_index_t& index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace, List& rows) const
        {
            yz_index_t fine_index = index;
            for (std::size_t c = d + 1; c < Base::dim; ++c)
            {
                fine_index[c - 1] = index[c - 1] << m_shift;
            }

            auto& child_row = std::get<d>(workspace.scratch_row);
            collect_child_row(fine_index, d_ic, workspace, child_row);

            const value_t round_up = (value_t{1} << m_shift) - 1;
            for (const auto& interval : child_row)
            {
                // first and last multiples of 2^shift inside [start, end);
                // add_interval drops the empty results and merges the
                // adjacent ones.
                rows.add_interval({(interval.start + round_up) >> m_shift, ((interval.end - 1) >> m_shift) + 1});
            }
        }

        template <std::size_t d, class List>
        void refine_row(const yz_index_t& index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace, List& rows) const
        {
            const value_t mask = (value_t{1} << m_shift) - 1;

            // A fine row index that is not a multiple of 2^shift lies between
            // two coarse rows: both must hold the point.
            yz_index_t coarse_index = index;
            std::array<std::size_t, Base::dim> split_directions{};
            std::size_t n_split = 0;
            for (std::size_t c = d + 1; c < Base::dim; ++c)
            {
                coarse_index[c - 1] = index[c - 1] >> m_shift;
                if ((index[c - 1] & mask) != 0)
                {
                    split_directions[n_split++] = c;
                }
            }

            auto& acc       = std::get<d>(workspace.scratch_acc);
            auto& child_row = std::get<d>(workspace.scratch_row);

            for (std::size_t corner = 0; corner < (std::size_t{1} << n_split); ++corner)
            {
                yz_index_t corner_index = coarse_index;
                for (std::size_t k = 0; k < n_split; ++k)
                {
                    if ((corner >> k) & 1u)
                    {
                        corner_index[split_directions[k] - 1] += 1;
                    }
                }

                if (corner == 0)
                {
                    collect_child_row(corner_index, d_ic, workspace, acc);
                }
                else
                {
                    collect_child_row(corner_index, d_ic, workspace, child_row);
                    intersect_in_place(acc, child_row);
                }

                if (acc.empty())
                {
                    return;
                }
            }

            // acc is sorted, disjoint and has no adjacent intervals, so the
            // refined intervals are disjoint too.
            for (const auto& interval : acc)
            {
                rows.add_interval({interval.start << m_shift, ((interval.end - 1) << m_shift) + 1});
            }
        }

        template <class List>
        static void intersect_in_place(List& acc, const List& other)
        {
            List result;
            auto a = acc.cbegin();
            auto b = other.cbegin();
            while (a != acc.cend() && b != other.cend())
            {
                const auto start = std::max(a->start, b->start);
                const auto end   = std::min(a->end, b->end);
                if (start < end)
                {
                    result.add_interval({start, end});
                }
                if (a->end < b->end)
                {
                    ++a;
                }
                else
                {
                    ++b;
                }
            }
            acc = std::move(result);
        }

        Set m_set;
        std::size_t m_level;
        bool m_coarsen;
        value_t m_shift;
    };

    /**
     * @brief Brings a set of points to another level (see PointProjection).
     */
    template <class Set>
    SAMURAI_INLINE auto point_projection(const Set& set, const std::size_t level)
    {
        using SetView = std::decay_t<decltype(self(set))>;
        return PointProjection<SetView>(self(set), level);
    }

} // namespace samurai
