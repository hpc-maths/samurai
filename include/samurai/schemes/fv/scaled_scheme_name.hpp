// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <iomanip>
#include <sstream>
#include <string>

namespace samurai::detail
{
    /**
     * The name of `scalar * scheme`, for a scheme named `name`: the scalar as an integer when it is one, in scientific notation
     * otherwise.
     */
    inline std::string scaled_scheme_name(double scalar, const std::string& name)
    {
        std::ostringstream stream;
        if (scalar == static_cast<int>(scalar))
        {
            stream << static_cast<int>(scalar) << " * " << name;
        }
        else
        {
            stream << std::setprecision(1) << std::scientific << scalar << " * " << name;
        }
        return stream.str();
    }
}
