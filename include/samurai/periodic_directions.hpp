// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <vector>

#include "samurai_config.hpp"
#include "stencil.hpp"

namespace samurai::detail
{
    template <std::size_t d, std::size_t dim>
    void
    get_periodic_directions(std::array<bool, dim> is_periodic, std::vector<DirectionVector<dim>>& directions, DirectionVector<dim>& current)
    {
        auto next = [&]()
        {
            if constexpr (d == dim - 1)
            {
                directions.push_back(current);
            }
            else
            {
                get_periodic_directions<d + 1>(is_periodic, directions, current);
            }
        };

        if (is_periodic[d])
        {
            current[d] = -1;
            next();

            current[d] = 1;
            next();
        }
        current[d] = 0;
        next();
    }

    // The directions, diagonals included, towards the periodic images of a cell: -1, 0 or 1 along each
    // periodic direction and 0 along the others.
    template <std::size_t dim>
    auto get_periodic_directions(const std::array<bool, dim>& is_periodic)
    {
        DirectionVector<dim> current{};
        std::vector<DirectionVector<dim>> directions;
        get_periodic_directions<0>(is_periodic, directions, current);
        directions.pop_back();
        return directions;
    }

    // value * 2^(-shift), rounded down, for a shift of either sign.
    template <class T>
    SAMURAI_INLINE T start_shift_neg(T value, T shift)
    {
        return shift >= 0 ? value >> shift : value << -shift;
    }

    template <std::size_t d, class Translation, std::size_t dim>
    void get_periodic_directions(const Translation& translation,
                                 int delta,
                                 std::array<bool, dim> is_periodic,
                                 std::vector<DirectionVector<dim>>& directions,
                                 DirectionVector<dim>& current)
    {
        auto next = [&]()
        {
            if constexpr (d == dim - 1)
            {
                directions.push_back(current);
            }
            else
            {
                get_periodic_directions<d + 1>(translation, delta, is_periodic, directions, current);
            }
        };

        if (is_periodic[d])
        {
            current[d] = start_shift_neg(-translation[d], delta);
            next();

            current[d] = start_shift_neg(translation[d], delta);
            next();
        }
        current[d] = 0;
        next();
    }

    // The same directions as translations: -translation[d], translation[d] or 0 along each periodic
    // direction d, shifted right by `delta`.
    template <class Translation, std::size_t dim>
    auto get_periodic_directions(const Translation& translation, int delta, const std::array<bool, dim>& is_periodic)
    {
        DirectionVector<dim> current{};
        std::vector<DirectionVector<dim>> directions;
        get_periodic_directions<0>(translation, delta, is_periodic, directions, current);
        directions.pop_back();
        return directions;
    }
}
