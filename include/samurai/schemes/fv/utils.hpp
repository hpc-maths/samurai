// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include "../../field/concepts.hpp"
#include "../../storage/containers.hpp"

namespace samurai
{
    enum class SchemeType
    {
        NonLinear,
        LinearHeterogeneous,
        LinearHomogeneous
    };

    template <class cfg>
    using StencilCells = CollapsStdArray<typename cfg::input_field_t::cell_t, cfg::stencil_size, true>;

    template <class cfg>
    using StencilValues = CollapsStdArray<typename cfg::input_field_t::local_data_type, cfg::stencil_size, scalar_field<typename cfg::input_field_t>>;

    template <class cfg>
    using JacobianMatrix = CollapsMatrix<typename cfg::input_field_t::value_type,
                                         cfg::output_field_t::n_comp,
                                         cfg::input_field_t::n_comp,
                                         scalar_field<typename cfg::input_field_t> && scalar_field<typename cfg::output_field_t>>;

    template <class cfg>
    using StencilJacobian = collapsable_algebraic_std_array<JacobianMatrix<cfg>, cfg::stencil_size, true>;

} // end namespace samurai
