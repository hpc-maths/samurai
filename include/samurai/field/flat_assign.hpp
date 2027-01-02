// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <tuple>
#include <type_traits>

#include <xtensor/containers/xadapt.hpp>
#include <xtensor/containers/xscalar.hpp>
#include <xtensor/core/xexpression.hpp>

#include "../field_expression.hpp"
#include "../storage/xtensor/noalias.hpp"
#include "../thread_blocks.hpp"
#include "concepts.hpp"

namespace samurai::detail
{
    // Assignment of a field expression over the whole storage.
    //
    // When every operand of `dest = expression` is a field of the same mesh (or a scalar), the storage of all the
    // fields is laid out the same way: element k of one is the element k of the others. The expression is then
    // evaluated element by element over the contiguous storage, by blocks that several threads can take, instead of
    // interval by interval over the cells.
    //
    // The storage holds the ghost cells too, so they are computed as well. Their value is meaningless after the
    // assignment (the field is flagged as not updated), and no output reads it before a ghost update rewrites it.

    /// A field whose values are plain numbers in a contiguous xtensor storage.
    template <class T>
    concept flat_field = field_like<T> && std::is_arithmetic_v<typename std::remove_cvref_t<T>::value_type>
                      && is_xtensor_container<std::remove_cvref_t<decltype(std::declval<const T&>().storage().data())>>;

    /// Operands that can be evaluated element by element: fields, scalars, and functions of these.
    template <class T>
    struct is_flat_operand : std::bool_constant<flat_field<T>>
    {
    };

    template <class T>
    struct is_flat_operand<xt::xscalar<T>> : std::is_arithmetic<std::remove_cvref_t<T>>
    {
    };

    template <class F, class... CT>
    struct is_flat_operand<field_function<F, CT...>> : std::conjunction<is_flat_operand<std::remove_cvref_t<CT>>...>
    {
    };

    template <class T>
    inline constexpr bool is_flat_operand_v = is_flat_operand<std::remove_cvref_t<T>>::value;

    /// True when every field of the expression has the mesh and the storage shape of `dest`.
    template <class Dest, class E>
    bool same_flat_layout(const Dest& dest, const E& e)
    {
        if constexpr (flat_field<E>)
        {
            return &e.mesh() == &dest.mesh() && E::n_comp == Dest::n_comp && e.storage().data().size() == dest.storage().data().size();
        }
        else if constexpr (is_field_expression<E>::value)
        {
            return std::apply(
                [&](const auto&... args)
                {
                    return (same_flat_layout(dest, args) && ...);
                },
                e.arguments());
        }
        else
        {
            return true; // scalar
        }
    }

    /// The operand on the elements [first, first + n) of the storage. Each function is evaluated into a temporary, as
    /// the assignment by intervals does: the result does not depend on how the storage is cut, and the compiler cannot
    /// fuse two operations of the expression into one with a single rounding.
    template <class E>
    auto flat_operand(const E& e, std::size_t first, std::size_t n)
    {
        if constexpr (flat_field<E>)
        {
            return xt::adapt(e.storage().data().data() + first, n, xt::no_ownership(), std::array<std::size_t, 1>{n});
        }
        else if constexpr (is_field_expression<E>::value)
        {
            return std::apply(
                [&](const auto&... args)
                {
                    return xt::eval(e.functor()(flat_operand(args, first, n)...));
                },
                e.arguments());
        }
        else
        {
            return e(); // scalar
        }
    }

    /// The elements of the storage are taken by tiles of this size, which fit in the cache: the temporaries stay small
    /// and the tiles do not depend on the number of threads.
    inline constexpr std::size_t flat_tile_size = 2048;

    /// Assigns `e` to `dest` over the whole storage. Returns false, and does nothing, when the expression does not
    /// qualify: the caller then goes through the cells.
    template <class Dest, class E>
    bool assign_flat([[maybe_unused]] Dest& dest, [[maybe_unused]] const E& e)
    {
#ifdef SAMURAI_CHECK_NAN
        // The NaN check is made by the accesses to the cells, which this path does not make.
        return false;
#else
        if constexpr (flat_field<Dest> && is_flat_operand_v<E>)
        {
            const std::size_t n = dest.storage().data().size();
            if (n != dest.mesh().nb_cells() * Dest::n_comp || !same_flat_layout(dest, e))
            {
                return false;
            }
            auto* out               = dest.storage().data().data();
            const std::size_t tiles = (n + flat_tile_size - 1) / flat_tile_size;
            for_each_block(
                tiles,
                [&](std::size_t first_tile, std::size_t last_tile)
                {
                    for (std::size_t t = first_tile; t < last_tile; ++t)
                    {
                        const std::size_t first = t * flat_tile_size;
                        const std::size_t size  = std::min(flat_tile_size, n - first);
                        auto dest_tile          = xt::adapt(out + first, size, xt::no_ownership(), std::array<std::size_t, 1>{size});
                        noalias(dest_tile)      = flat_operand(e, first, size);
                    }
                },
                thread_tuning().flat_block_threshold / flat_tile_size);
            return true;
        }
        else
        {
            return false;
        }
#endif
    }
}
