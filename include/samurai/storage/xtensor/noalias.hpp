// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <type_traits>
#include <utility>

#include <xtensor/core/xexpression.hpp>
#include <xtensor/core/xsemantic.hpp>
// xt::noalias has its own header up to xtensor 0.27, and comes with xsemantic.hpp since 0.28.
#if __has_include(<xtensor/core/xnoalias.hpp>)
#include <xtensor/core/xnoalias.hpp>
#endif

namespace samurai
{
    /**
     * The left-hand side `exp` of an assignment whose right-hand side does not overlap it: the values are written
     * without a temporary. `exp` keeps its value category and its constness, so a temporary view is accepted.
     */
    template <class E>
        requires xt::is_xexpression<std::remove_cvref_t<E>>::value
    auto noalias(E&& exp)
    {
        return xt::noalias(std::forward<E>(exp));
    }
}
