// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cassert>
#include <cstddef>
#include <limits>
#include <type_traits>

/// Default maximum level of the meshes that use the default configuration.
///
/// Set SAMURAI_MAX_LEVEL with the CMake option of the same name, or as a
/// compile definition of the whole program: every translation unit that uses
/// samurai must see the same value. It sets the number of per-level entries of
/// the default CellArray and CellList types. To give a single mesh type more
/// levels, use mesh_config<dim, prediction_stencil_radius, max_level> instead.
#ifndef SAMURAI_MAX_LEVEL
#define SAMURAI_MAX_LEVEL 20
#endif

/**
 * @brief Inlining macros.
 *
 * SAMURAI_INLINE follows the CMake options:
 * - SAMURAI_FORCE_INLINE=ON: forced inlining, as SAMURAI_ALWAYS_INLINE.
 * - SAMURAI_ENABLE_INLINE=ON (default): the standard `inline` keyword.
 * - both OFF: nothing, for analysis and debugging.
 *
 * SAMURAI_ALWAYS_INLINE forces inlining whatever the CMake options. Use it on
 * the small functions a flux function calls for every face:
 * - GCC/Clang: `inline __attribute__((always_inline))`
 * - MSVC: `__forceinline`
 * - others: falls back to `inline`
 */
#if defined(_MSC_VER)
#define SAMURAI_ALWAYS_INLINE __forceinline
#elif defined(__GNUC__) || defined(__clang__)
#define SAMURAI_ALWAYS_INLINE inline __attribute__((always_inline))
#else
#define SAMURAI_ALWAYS_INLINE inline
#endif

#if defined(SAMURAI_FORCE_INLINE)
#define SAMURAI_INLINE SAMURAI_ALWAYS_INLINE
#elif defined(SAMURAI_ENABLE_INLINE)
#define SAMURAI_INLINE inline
#else
#define SAMURAI_INLINE
#endif

namespace samurai
{
    static constexpr bool disable_color = true;

    template <class TValue, class TIndex>
    struct Interval;

    template <std::size_t order, bool dest_on_level, class T1, class T2>
    SAMURAI_INLINE auto prediction(T1& field_dest, const T2& field_src);

    namespace default_config
    {
        using index_t    = signed long long int;
        using value_t    = int;
        using interval_t = Interval<value_t, index_t>;

        static constexpr std::size_t max_level         = SAMURAI_MAX_LEVEL;
        static constexpr int ghost_width               = 1;
        static constexpr int graduation_width          = 1;
        static constexpr int prediction_stencil_radius = 1;

        // With N cells of level 0 between the origin and the far end of the domain,
        // the last cell index at level l is N * 2^l - 1 and the exclusive interval
        // end is N * 2^l. Both must fit in value_t. This check covers N = 1 only.
        static_assert(max_level < std::numeric_limits<value_t>::digits,
                      "SAMURAI_MAX_LEVEL is too large: the interval ends of the unit domain overflow value_t at this level");

        static constexpr bool use_native_expand = true;

        inline auto default_prediction_fn = [](auto& new_field, const auto& old_field) // cppcheck-suppress constParameterReference
        {
            constexpr std::size_t pred_order = std::decay_t<decltype(new_field)>::mesh_t::config_t::prediction_stencil_radius;
            return prediction<pred_order, true>(new_field, old_field);
        };
    }
}
