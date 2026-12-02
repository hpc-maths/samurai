// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>

#include "../../../arguments.hpp"
#include "../../../field/concepts.hpp"
#include "../../../tables/entry_table.hpp"
#include "flux_definition.hpp"
#include "flux_kernel.hpp"

// The two directions of the bridge between the flux functions of a FluxDefinition (std::function on the
// containers of the scheme) and the flux kernels of flux_kernel.hpp (functors on pointers).
namespace samurai
{
    namespace detail
    {
        template <class cfg>
        struct flux_kernel_traits
        {
            using value_type                        = typename cfg::input_field_t::value_type;
            static constexpr std::size_t stencil    = cfg::stencil_size;
            static constexpr std::size_t n_comp     = cfg::input_field_t::n_comp;
            static constexpr std::size_t out_n_comp = cfg::output_field_t::n_comp;
        };

        // Whether the fields of the scheme can be read and written through pointers to their data, the components
        // of a cell next to each other: the data of the fields are xtensor containers of one value type.
        template <class cfg>
        constexpr bool flux_tables_supported()
        {
            using input_t  = typename cfg::input_field_t;
            using output_t = typename cfg::output_field_t;
            return is_xtensor_container<typename input_t::data_type::container_t>
                && is_xtensor_container<typename output_t::data_type::container_t>
                && std::is_same_v<typename input_t::value_type, typename output_t::value_type>;
        }

        // The number of stored cells of a field: its cells and its ghosts.
        template <class Field>
        std::size_t stored_cells(const Field& field)
        {
            return field.array().size() / Field::n_comp;
        }
    }

    /**
     * A conservative flux function of a FluxDefinition as a flux kernel. It copies the pointed values into the
     * containers the function takes and calls it through the std::function: this is the cost of the function.
     * The cells of the StencilData are left empty, and so the function must not read them or its levels.
     * Not thread-safe: it holds the containers it passes.
     */
    template <class cfg>
    class FunctionFluxKernel
    {
        using traits = detail::flux_kernel_traits<cfg>;
        using T      = typename traits::value_type;
        using func_t = typename NormalFluxDefinition<cfg>::cons_flux_func;

      public:

        explicit FunctionFluxKernel(const func_t& function)
            : m_function(&function)
            , m_data(m_cells)
        {
        }

        FunctionFluxKernel(const FunctionFluxKernel&)            = delete;
        FunctionFluxKernel& operator=(const FunctionFluxKernel&) = delete;

        void operator()(std::size_t, const std::array<const T*, traits::stencil>& values, double h, T* flux) const
        {
            for (std::size_t s = 0; s < traits::stencil; ++s)
            {
                if constexpr (cfg::input_field_t::is_scalar)
                {
                    m_values[s] = values[s][0];
                }
                else
                {
                    for (std::size_t c = 0; c < traits::n_comp; ++c)
                    {
                        m_values[s](c) = values[s][c];
                    }
                }
            }
            m_data.cell_length = h;
            (*m_function)(m_flux, m_data, m_values);
            for (std::size_t c = 0; c < traits::out_n_comp; ++c)
            {
                if constexpr (cfg::output_field_t::is_scalar)
                {
                    flux[c] = m_flux;
                }
                else
                {
                    flux[c] = m_flux(static_cast<flux_index_type>(c));
                }
            }
        }

      private:

        const func_t* m_function;
        mutable StencilCells<cfg> m_cells{};
        mutable StencilData<cfg> m_data;
        mutable StencilValues<cfg> m_values{};
        mutable FluxValue<cfg> m_flux{};
    };

    namespace detail
    {
        /**
         * Whether the flux tables evaluate the application of a scheme of configuration cfg on this mesh: no
         * fluxes at finer levels, no periodic direction, no parameter field, and a stencil within the ghost width
         * of the mesh (the check of the explicit application, which the tables bypass).
         * `finer_level_flux` is the setting of the scheme.
         */
        template <class cfg, class Mesh>
        bool flux_tables_applicable(const Mesh& mesh, int finer_level_flux)
        {
            if constexpr (!flux_tables_supported<cfg>() || cfg::has_parameter_field)
            {
                return false;
            }
            else
            {
                return args::finer_level_flux == 0 && finer_level_flux == 0 && !mesh.is_periodic()
                    && static_cast<int>(cfg::stencil_size) <= static_cast<int>(mesh.cfg().max_stencil_size());
            }
        }

        /**
         * Adds to `output` the contributions of the fluxes of the direction d, computed by `kernel` on the
         * rows of the flux table of `input`'s mesh. The ghosts of `input` are up to date and the boundary
         * conditions of the direction applied.
         */
        template <class cfg, class Kernel, class Stencil, class InputField, class OutputField>
        void apply_flux_tables(const Kernel& kernel,
                               const Stencil& stencil,
                               bool include_boundary_fluxes,
                               std::size_t d,
                               InputField& input,
                               OutputField& output)
        {
            using traits = flux_kernel_traits<cfg>;

            const auto& mesh = input.mesh();
            const auto key   = make_flux_rows_key(d, stencil, include_boundary_fluxes);
            with_flux_rows(mesh,
                           key,
                           [&](std::span<const FluxRow<traits::stencil>> flux_rows)
                           {
                               dispatch_flux_rows<traits::stencil, traits::n_comp, traits::out_n_comp>(
                                   kernel,
                                   flux_rows,
                                   d,
                                   static_cast<const typename traits::value_type*>(input.data()),
                                   stored_cells(input),
                                   output.data());
                           });
            output.ghosts_updated() = false;
        }
    }
}
