// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>

#include <utility>

#include "../samurai_config.hpp"
#include "traversers/set_traverser_base.hpp"

namespace samurai
{
    ////////////////////////////////////////////////////////////////////////
    //// Forward Declarations
    ////////////////////////////////////////////////////////////////////////

    /**
     * Traits used by `SetBase<UndefinedSet>`
     * it must define:
     * 1. a template type traverser_t
     * 2. a Workspace class
     * 3. a constexpr dim() method
     */
    template <class UndefinedSet>
    struct SetTraits;

    template <class Derived>
    class SetBase;

    template <class Set>
    class Projection;

    template <class Set, class Func>
    void apply(const SetBase<Set>& set, Func&& func);

    /**
     * True for a set expression whose integer coordinates name points (a
     * point set projection, or an expression built on one), false for the
     * cell-centred ones. Point sets must not change level implicitly, since
     * the implicit rule is the cell-centred one.
     */
    template <class Set>
    struct is_point_set : std::false_type
    {
    };

    template <class Set>
    inline constexpr bool is_point_set_v = is_point_set<std::decay_t<Set>>::value;

    ////////////////////////////////////////////////////////////////////////
    //// Class definition
    ////////////////////////////////////////////////////////////////////////

    template <class Derived>
    class SetBase
    {
        using DerivedTraits = SetTraits<Derived>;

      public:

        template <std::size_t d>
        using traverser_t = typename DerivedTraits::template traverser_t<d>;
        using Workspace   = typename DerivedTraits::Workspace;

        using interval_t = typename traverser_t<0>::interval_t;
        using value_t    = typename interval_t::value_t;

        using yz_index_t = xt::xtensor_fixed<value_t, xt::xshape<DerivedTraits::dim() - 1>>;

        using to_lca_t       = LevelCellArray<DerivedTraits::dim(), interval_t>;
        using to_lca_coord_t = typename to_lca_t::coords_t;

        static constexpr std::size_t dim = DerivedTraits::dim();

        const Derived& derived_cast() const
        {
            return static_cast<const Derived&>(*this);
        }

        Derived& derived_cast()
        {
            return static_cast<Derived&>(*this);
        }

        SAMURAI_INLINE std::size_t level() const
        {
            return derived_cast().level_impl();
        }

        SAMURAI_INLINE bool exist() const
        {
            return derived_cast().exist_impl();
        }

        SAMURAI_INLINE bool empty() const
        {
            return derived_cast().empty_impl();
        }

        template <std::size_t d>
        SAMURAI_INLINE void
        init_workspace(const std::size_t n_traversers, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace) const
        {
            derived_cast().init_workspace_impl(n_traversers, d_ic, workspace);
        }

        //// Only works for increasing index
        template <std::size_t d>
        SAMURAI_INLINE traverser_t<d>
        get_traverser(const yz_index_t& index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace) const
        {
            return derived_cast().get_traverser_impl(index, d_ic, workspace);
        }

        //// Works for random indexes but might be slower
        template <std::size_t d>
        SAMURAI_INLINE traverser_t<d>
        get_traverser_unordered(const yz_index_t& index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace) const
        {
            return derived_cast().get_traverser_unordered_impl(index, d_ic, workspace);
        }

        SAMURAI_INLINE Projection<Derived> on(const std::size_t level) const;

        template <class Func>
        void operator()(Func&& func) const
        {
            apply(derived_cast(), std::forward<Func>(func));
        }

        template <class... ApplyOp>
        void apply_op(ApplyOp&&... op) const
        {
            const std::size_t l = level();

            auto func = [l, &op...](auto& interval, auto& index)
            {
                (op(l, interval, index), ...);
            };
            apply(derived_cast(), func);
        }

        to_lca_t to_lca() const
        {
            return to_lca_t(*this);
        }

        to_lca_t to_lca(const to_lca_coord_t& origin_point, const double scaling_factor) const
        {
            return to_lca_t(*this, origin_point, scaling_factor);
        }

      protected:

        SAMURAI_INLINE bool empty_default_impl() const
        {
            yz_index_t index;
            index.fill(0); // xt::xtensor_fixed does not zero-initialize; empty_default_impl_rec reads index before all components are set
            Workspace workspace;
            return empty_default_impl_rec(index, std::integral_constant<std::size_t, dim - 1>{}, workspace);
        }

        template <std::size_t d>
        bool empty_default_impl_rec(yz_index_t& index, std::integral_constant<std::size_t, d> d_ic, Workspace& workspace) const
        {
            using current_interval_t = typename traverser_t<d>::current_interval_t;

            init_workspace(1, d_ic, workspace);

            for (traverser_t<d> traverser = get_traverser(index, d_ic, workspace); !traverser.is_empty(); traverser.next_interval())
            {
                current_interval_t interval = traverser.current_interval();

                if constexpr (d == 0)
                {
                    return false;
                }
                else
                {
                    for (index[d - 1] = interval.start; index[d - 1] != interval.end; ++index[d - 1])
                    {
                        if (not empty_default_impl_rec(index, std::integral_constant<std::size_t, d - 1>{}, workspace))
                        {
                            return false;
                        }
                    }
                }
            }

            return true;
        }
    };

#define SAMURAI_SET_TYPEDEFS                                    \
    using Base = SetBase<Self>;                                 \
                                                                \
    template <std::size_t d>                                    \
    using traverser_t = typename Base::template traverser_t<d>; \
                                                                \
    using Workspace = typename Base::Workspace;                 \
                                                                \
    using interval_t = typename Base::interval_t;               \
    using value_t    = typename Base::value_t;                  \
                                                                \
    using yz_index_t = typename Base::yz_index_t;

    template <typename T>
    struct IsSet : std::bool_constant<std::is_base_of<SetBase<T>, T>::value>
    {
    };

    template <class Set>
    const Set& self(const SetBase<Set>& set)
    {
        return set.derived_cast();
    }

} // namespace samurai

#include "projection.hpp"

namespace samurai
{

    template <class Derived>
    Projection<Derived> SetBase<Derived>::on(const std::size_t level) const
    {
        return Projection<Derived>(derived_cast(), level);
    }

}
