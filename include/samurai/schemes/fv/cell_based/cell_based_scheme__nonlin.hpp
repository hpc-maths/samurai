// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "../../../field/concepts.hpp"
#include "cell_based_scheme.hpp"

#include <fmt/format.h>
#include <stdexcept>

namespace samurai
{
    template <class cfg, class bdry_cfg>
    class CellBasedScheme<cfg, bdry_cfg, std::enable_if_t<cfg::scheme_type == SchemeType::NonLinear>>
        : public FVScheme<CellBasedScheme<cfg, bdry_cfg>, cfg, bdry_cfg>
    {
        using base_class = FVScheme<CellBasedScheme<cfg, bdry_cfg>, cfg, bdry_cfg>;

      public:

        using base_class::dim;
        using size_type = typename base_class::size_type;

        using cfg_t            = cfg;
        using bdry_cfg_t       = bdry_cfg;
        using input_field_t    = typename base_class::input_field_t;
        using output_field_t   = typename base_class::output_field_t;
        using mesh_t           = typename base_class::mesh_t;
        using field_value_type = typename base_class::field_value_type;

        using scheme_definition_t = CellBasedSchemeDefinition<cfg>;
        using scheme_stencil_t    = typename scheme_definition_t::scheme_stencil_t;
        using stencil_cells_t     = typename scheme_definition_t::stencil_cells_t;
        using scheme_func         = typename scheme_definition_t::scheme_func;
        using local_scheme_func   = typename scheme_definition_t::local_scheme_func;
        using jacobian_func       = typename scheme_definition_t::jacobian_func;
        using local_jacobian_func = typename scheme_definition_t::local_jacobian_func;

      private:

        scheme_definition_t m_scheme_definition;

      public:

        explicit CellBasedScheme(const scheme_definition_t& scheme_definition)
            : m_scheme_definition(scheme_definition)
        {
        }

        CellBasedScheme() = default;

        auto& scheme_definition()
        {
            return m_scheme_definition;
        }

        auto& stencil() const
        {
            return m_scheme_definition.stencil;
        }

        auto& stencil()
        {
            return m_scheme_definition.stencil;
        }

        void set_stencil(const scheme_stencil_t& stencil)
        {
            m_scheme_definition.stencil = stencil;
        }

        void set_stencil(scheme_stencil_t&& stencil)
        {
            m_scheme_definition.stencil = stencil;
        }

        const scheme_func& scheme_function() const
        {
            return m_scheme_definition.scheme_function;
        }

        scheme_func& scheme_function()
        {
            return m_scheme_definition.scheme_function;
        }

        const local_scheme_func& local_scheme_function() const
        {
            return m_scheme_definition.local_scheme_function;
        }

        local_scheme_func& local_scheme_function()
        {
            return m_scheme_definition.local_scheme_function;
        }

        template <class scheme_function_t>
        void set_scheme_function(scheme_function_t scheme_function)
        {
            m_scheme_definition.scheme_function = scheme_function;
            if constexpr (cfg::stencil_size == 1)
            {
                m_scheme_definition.local_scheme_function = scheme_function;
            }
        }

        void contribution(SchemeValue<cfg>& value, const stencil_cells_t& stencil_cells, input_field_t& field) const
        {
            m_scheme_definition.scheme_function(value, stencil_cells, field);
        }

        const jacobian_func& jacobian_function() const
        {
            return m_scheme_definition.jacobian_function;
        }

        jacobian_func& jacobian_function()
        {
            return m_scheme_definition.jacobian_function;
        }

        const local_jacobian_func& local_jacobian_function() const
        {
            return m_scheme_definition.local_jacobian_function;
        }

        local_jacobian_func& local_jacobian_function()
        {
            return m_scheme_definition.local_jacobian_function;
        }

        template <class jacobian_function_t>
        void set_jacobian_function(jacobian_function_t jacobian_function)
        {
            m_scheme_definition.jacobian_function = jacobian_function;
            if constexpr (cfg::stencil_size == 1)
            {
                m_scheme_definition.local_jacobian_function = jacobian_function;
            }
        }

        void jacobian_coefficients(StencilJacobian<cfg>& jac, const stencil_cells_t& stencil_cells, input_field_t& field) const
        {
            m_scheme_definition.jacobian_function(jac, stencil_cells, field);
        }

        SAMURAI_INLINE field_value_type contrib_cmpnent(const SchemeValue<cfg>& coeffs, [[maybe_unused]] size_type field_i) const
        {
            if constexpr (scalar_field<output_field_t>)
            {
                return coeffs;
            }
            else
            {
                return coeffs(field_i);
            }
        }

        /**
         * This function is used in the Explicit class to iterate over the stencil centers
         * and receive the contribution computed from the stencil.
         */
        template <class Func>
        void for_each_stencil_center(input_field_t& field, Func&& apply_contrib) const
        {
            SchemeValue<cfg> value;

            for_each_stencil(field.mesh(),
                             stencil(),
                             [&](auto& stencil_cells)
                             {
                                 if constexpr (cfg::stencil_size == 1)
                                 {
                                     contribution(value, stencil_cells[0], field);
                                     apply_contrib(stencil_cells[cfg::center_index], value);
                                 }
                                 else
                                 {
                                     contribution(value, stencil_cells, field);
                                     apply_contrib(stencil_cells[cfg::center_index], value);
                                 }
                             });
        }

        /**
         * This function is used in the Assembly class to iterate over the stencils
         * and receive the Jacobian coefficients.
         */
        template <class Func>
        void for_each_stencil_and_coeffs(input_field_t& field, Func&& apply_jacobian_coeffs) const
        {
            if (!jacobian_function())
            {
                throw std::runtime_error(fmt::format("The jacobian function of operator '{}' has not been implemented.\n"
                                                     "Use option -snes_mf or -snes_fd for an automatic computation of the jacobian matrix.",
                                                     this->name()));
            }

            StencilJacobian<cfg> coeffs;

            for_each_stencil(field.mesh(),
                             stencil(),
                             [&](auto& stencil_cells)
                             {
                                 if constexpr (cfg::stencil_size == 1)
                                 {
                                     jacobian_coefficients(coeffs, stencil_cells[0], field);
                                     apply_jacobian_coeffs(stencil_cells, coeffs);
                                 }
                                 else
                                 {
                                     jacobian_coefficients(coeffs, stencil_cells, field);
                                     apply_jacobian_coeffs(stencil_cells, coeffs);
                                 }
                             });
        }
    };

} // end namespace samurai
