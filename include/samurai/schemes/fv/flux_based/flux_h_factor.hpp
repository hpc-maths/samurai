// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cmath>
#include <cstddef>

#include "../../../samurai_config.hpp"

namespace samurai::detail
{
    // The factor that turns a flux through a face of length h_face into a contribution to a cell of length h_cell.
    template <std::size_t dim>
    SAMURAI_INLINE double flux_h_factor(double h_face, double h_cell)
    {
        double face_measure = std::pow(h_face, dim - 1);
        double cell_measure = std::pow(h_cell, dim);
        return face_measure / cell_measure;
    }
}
