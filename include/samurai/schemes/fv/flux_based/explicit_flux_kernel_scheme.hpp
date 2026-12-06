// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cassert>
#include <cstddef>
#include <memory>

#include "../../explicit_scheme.hpp"
#include "../explicit_FV_scheme.hpp"
#include "explicit_flux_based_scheme__nonlin.hpp"
#include "flux_function_kernel.hpp"
#include "flux_kernel_scheme.hpp"

namespace samurai
{
    /**
     * Explicit application of a scheme with a flux kernel.
     */
    template <class cfg, class bdry_cfg, class Kernel>
    class Explicit<FluxKernelScheme<cfg, bdry_cfg, Kernel>> : public ExplicitFVScheme<FluxKernelScheme<cfg, bdry_cfg, Kernel>>
    {
        using base_class = ExplicitFVScheme<FluxKernelScheme<cfg, bdry_cfg, Kernel>>;

        using scheme_t       = typename base_class::scheme_t;
        using input_field_t  = typename base_class::input_field_t;
        using output_field_t = typename base_class::output_field_t;
        using base_class::scheme;

      public:

        using base_class::apply;

        explicit Explicit(scheme_t& s)
            : base_class(s)
        {
        }

        void apply(std::size_t d, output_field_t& output_field, input_field_t& input_field) override
        {
            scheme().apply_directional_bc(input_field, d);
            assert(input_field.ghosts_updated());

            const auto blocker = detail::flux_tables_fallback<cfg>(input_field.mesh(), scheme().finer_level_flux(), d);
            const auto report  = detail::make_flux_tables_report(scheme().flux_tables_requested(), blocker);
            scheme().record_flux_tables_report(d, report, scheme().name());

            if (report.used)
            {
                detail::apply_flux_tables<cfg>(scheme().kernel(),
                                               scheme().flux_definition()[d].stencil,
                                               scheme().include_boundary_fluxes(),
                                               scheme().finer_level_flux(),
                                               d,
                                               input_field,
                                               output_field);
            }
            else
            {
                // The legacy traversal, with the kernel called directly. Its scheme is only an adapter that carries the geometry of
                // the direction and the settings of this one, copied at each application so that it never holds a stale copy of
                // what the user changed in between. It holds no flux function.
                auto& legacy                          = legacy_adapter();
                legacy.flux_definition()[d].direction = scheme().flux_definition()[d].direction;
                legacy.flux_definition()[d].stencil   = scheme().flux_definition()[d].stencil;
                copy_flux_settings(legacy, scheme());
                // The direction is turned into a flux_direction here, once for the whole traversal of the direction: the flux
                // function passes it on to the kernel at each interface without a branch.
                detail::with_flux_direction<cfg::dim>(
                    d,
                    [&](auto direction)
                    {
                        const KernelFluxFunction<cfg, Kernel, decltype(direction)::value> flux_function(scheme().kernel(), direction);
                        make_explicit(legacy).apply_legacy(d, output_field, input_field, flux_function);
                    });
            }
        }

      private:

        using legacy_scheme_t = FluxBasedScheme<cfg, bdry_cfg>;

        // The adapter of the legacy traversal, built once per explicit application, with the geometry of the scheme and no flux function.
        legacy_scheme_t& legacy_adapter()
        {
            if (!m_legacy)
            {
                m_legacy = std::make_shared<legacy_scheme_t>(scheme().flux_definition());
            }
            return *m_legacy;
        }

        std::shared_ptr<legacy_scheme_t> m_legacy;
    };
}
