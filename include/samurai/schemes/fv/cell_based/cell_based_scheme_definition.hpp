// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "../utils.hpp"
#include "local_field.hpp"
#include <functional>

namespace samurai
{
    template <SchemeType scheme_type_,
              std::size_t stencil_radius_,
              std::size_t stencil_size_,
              std::size_t center_index_,
              std::size_t contiguous_indices_start_,
              std::size_t contiguous_indices_size_,
              class output_field_t_,
              class input_field_t_>
    struct CellBasedSchemeConfig
    {
        static constexpr SchemeType scheme_type               = scheme_type_;
        static constexpr std::size_t stencil_radius           = stencil_radius_;
        static constexpr std::size_t stencil_size             = stencil_size_;
        static constexpr std::size_t center_index             = center_index_;
        static constexpr std::size_t contiguous_indices_start = contiguous_indices_start_;
        static constexpr std::size_t contiguous_indices_size  = contiguous_indices_size_;
        using output_field_t                                  = std::decay_t<output_field_t_>;
        using input_field_t                                   = std::decay_t<input_field_t_>;
        using parameter_field_t                               = void*; // unused in cell-based schemes but must exist
        static constexpr bool has_parameter_field = !std::is_same_v<parameter_field_t, void*>; // cppcheck-suppress unusedStructMember

        // deprecated interface
        [[deprecated("Use stencil_radius instead")]] static constexpr std::size_t neighbourhood_width = stencil_radius_;
    };

    template <SchemeType scheme_type, std::size_t stencil_radius, class output_field_t, class input_field_t>
    using StarStencilSchemeConfig = CellBasedSchemeConfig<scheme_type,
                                                          stencil_radius,
                                                          // ---- Stencil size
                                                          // Cell-centered Finite Volume scheme:
                                                          // center + 'stencil_radius' neighbours in each Cartesian direction (2*dim
                                                          // directions) --> 1+2=3 in 1D
                                                          //                 1+4=5 in 2D
                                                          1 + 2 * input_field_t::dim * stencil_radius,
                                                          // ---- Index of the stencil center
                                                          // (as defined in star_stencil())
                                                          stencil_radius,
                                                          // ---- Start index and size of contiguous cell indices
                                                          // (as defined in star_stencil())
                                                          0,
                                                          1 + 2 * stencil_radius,
                                                          // ---- Output field
                                                          output_field_t,
                                                          // ---- Input field
                                                          input_field_t>;

    template <SchemeType scheme_type, class output_field_t, class input_field_t>
    using LocalCellSchemeConfig = StarStencilSchemeConfig<scheme_type, 0, output_field_t, input_field_t>;

    template <class cfg>
    using StencilCoeffs = StencilJacobian<cfg>;

    template <class cfg>
    struct CellBasedSchemeDefinitionBase
    {
        static constexpr std::size_t dim = cfg::input_field_t::dim;
        using scheme_stencil_t           = StencilAnalyzer<cfg::stencil_size, dim>;
        scheme_stencil_t stencil;

        CellBasedSchemeDefinitionBase()
        {
            if constexpr (cfg::stencil_size == 1 + 2 * dim * cfg::stencil_radius && cfg::stencil_radius <= 2)
            {
                stencil = samurai::star_stencil<dim, cfg::stencil_radius>();
            }
        }
    };

    /**
     * Defines how to compute a cell-based scheme.
     * The primary template is empty: it is specialized for each scheme type (see below),
     * and each specialization inherits from @ref CellBasedSchemeDefinitionBase.
     */
    template <class cfg, class enable = void>
    struct CellBasedSchemeDefinition
    {
    };

    template <class cfg>
    using SchemeValue = typename cfg::output_field_t::local_data_type;

    /**
     * Specialization of @ref CellBasedSchemeDefinition.
     * Defines how to compute a NON-LINEAR cell-based scheme.
     */
    template <class cfg>
    struct CellBasedSchemeDefinition<cfg, std::enable_if_t<cfg::scheme_type == SchemeType::NonLinear>> : CellBasedSchemeDefinitionBase<cfg>
    {
        using field_t = typename cfg::input_field_t;

        using stencil_cells_t = StencilCells<cfg>;

        using scheme_func   = std::function<void(SchemeValue<cfg>&, const stencil_cells_t&, const field_t&)>;
        using jacobian_func = std::function<void(StencilJacobian<cfg>&, const stencil_cells_t&, const field_t&)>;

        // Specific to implicit local schemes (unused otherwise):
        // same as 'scheme_func', but with 'LocalField<field_t>' instead of 'field_t'
        using local_scheme_func = std::function<void(SchemeValue<cfg>&, const stencil_cells_t&, const LocalField<field_t>&)>;
        // same as 'jacobian_func', but with 'LocalField<field_t>' instead of 'field_t'
        using local_jacobian_func = std::function<void(StencilJacobian<cfg>&, const stencil_cells_t&, const LocalField<field_t>&)>;

        scheme_func scheme_function     = nullptr;
        jacobian_func jacobian_function = nullptr;

        // Specific to implicit local schemes (unused otherwise)
        local_scheme_func local_scheme_function     = nullptr;
        local_jacobian_func local_jacobian_function = nullptr;
    };

    /**
     * Specialization of @ref CellBasedSchemeDefinition.
     * Defines how to compute a LINEAR and HETEROGENEOUS cell-based scheme.
     */
    template <class cfg>
    struct CellBasedSchemeDefinition<cfg, std::enable_if_t<cfg::scheme_type == SchemeType::LinearHeterogeneous>>
        : CellBasedSchemeDefinitionBase<cfg>
    {
        using get_coefficients_func = std::function<void(StencilCoeffs<cfg>&, const StencilCells<cfg>&)>;

        get_coefficients_func get_coefficients_function = nullptr;
    };

    /**
     * Specialization of @ref CellBasedSchemeDefinition.
     * Defines how to compute a LINEAR and HOMOGENEOUS cell-based scheme.
     */
    template <class cfg>
    struct CellBasedSchemeDefinition<cfg, std::enable_if_t<cfg::scheme_type == SchemeType::LinearHomogeneous>>
        : CellBasedSchemeDefinitionBase<cfg>
    {
        using get_coefficients_func = std::function<void(StencilCoeffs<cfg>&, double)>;

        get_coefficients_func get_coefficients_function = nullptr;
    };

} // end namespace samurai
