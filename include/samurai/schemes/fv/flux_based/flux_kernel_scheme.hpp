// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>

#include "../FV_scheme.hpp"
#include "conservative_flux_settings.hpp"
#include "flux_based_scheme__nonlin.hpp"
#include "flux_function_kernel.hpp"
#include "flux_kernel.hpp"

// The scheme of a flux kernel and its factory. Its explicit application is in explicit_flux_kernel_scheme.hpp, its
// algebra (scalar * scheme, sums, type erasure) in flux_kernel_algebra.hpp.
namespace samurai
{
    /**
     * A flux kernel as a conservative flux function of a FluxDefinition, for the direction d, called through a std::function:
     * see to_flux_based_scheme(). The direction is turned into a flux_direction here, once, and not at each call.
     */
    template <class cfg, class Kernel>
    typename NormalFluxDefinition<cfg>::cons_flux_func make_cons_flux_function(const Kernel& kernel, std::size_t d)
    {
        typename NormalFluxDefinition<cfg>::cons_flux_func function;
        detail::with_flux_direction<cfg::dim>(
            d,
            [&](auto direction)
            {
                function = [kernel, direction](FluxValue<cfg>& flux, const StencilData<cfg>& data, const StencilValues<cfg>& values)
                {
                    KernelFluxFunction<cfg, Kernel, decltype(direction)::value>(kernel, direction).conservative(flux, data, values);
                };
            });
        return function;
    }

    /**
     * Non-linear, conservative flux-based scheme whose flux is a flux kernel (see flux_kernel.hpp): a functor
     * whose type is a template parameter, so that the loop over the interfaces calls it without an indirection.
     * The fluxes are evaluated from flux tables, recorded once per mesh, unless use_flux_tables(false) was called.
     *
     *     using cfg = FluxConfig<SchemeType::NonLinear, 2, Field, Field>;
     *     auto scheme = make_flux_based_scheme<cfg>(my_kernel);
     *     auto du = scheme(u);
     *
     * It is applied, composed (`scalar * scheme`, `scheme1 + scheme2`) and added to others as a FluxBasedScheme is, and
     * has no Jacobian: it cannot be assembled. The direction and the stencil of each direction come from the
     * FluxDefinition it is given, whose functions are not used.
     *
     * The tables are decided per direction: a direction where they do not apply (periodicity in this direction, parameter
     * field, fields in another container than xtensor's, a stencil radius larger than the max stencil radius of the mesh, fluxes at finer
     * levels they do not compute, see FluxTablesFallback) runs the kernel on the legacy traversal of the interfaces, called directly and
     * not through a std::function, while the other directions use the tables. flux_tables_report(d) says what the last application did and
     * why (see NonLinearFluxSettings), and warn_on_flux_tables_fallback() prints it once.
     */
    template <class cfg, class bdry_cfg, class Kernel>
    class FluxKernelScheme : public FVScheme<FluxKernelScheme<cfg, bdry_cfg, Kernel>, cfg, bdry_cfg>,
                             public BoundaryFluxSettings,
                             public NonLinearFluxSettings<cfg::dim, cfg::stencil_size>
    {
        static_assert(cfg::scheme_type == SchemeType::NonLinear, "A scheme with a flux kernel is a non-linear scheme.");

      public:

        using base_class = FVScheme<FluxKernelScheme<cfg, bdry_cfg, Kernel>, cfg, bdry_cfg>;

        using cfg_t      = cfg;
        using bdry_cfg_t = bdry_cfg;
        using kernel_t   = Kernel;
        using typename base_class::input_field_t;
        using typename base_class::output_field_t;
        using typename base_class::size_type;

        static constexpr std::size_t dim          = base_class::dim;
        static constexpr std::size_t stencil_size = cfg::stencil_size;

        static_assert(flux_kernel<Kernel, typename input_field_t::value_type, cfg::stencil_size, dim>,
                      "A flux kernel is callable as kernel(direction, values, h, flux) in every direction, see flux_kernel.hpp.");
        static_assert(detail::flux_tables_supported<cfg>(),
                      "A scheme with a flux kernel needs fields stored by cells in xtensor containers.");
        static_assert(!cfg::has_parameter_field, "A scheme with a flux kernel cannot have a parameter field.");

        explicit FluxKernelScheme(const Kernel& kernel, const FluxDefinition<cfg>& geometry = FluxDefinition<cfg>())
            : NonLinearFluxSettings<cfg::dim, cfg::stencil_size>(true)
            , m_kernel(kernel)
            , m_geometry(geometry)
        {
        }

        const Kernel& kernel() const
        {
            return m_kernel;
        }

        /**
         * The direction and the stencil of each direction. Its flux functions are not used.
         */
        const FluxDefinition<cfg>& flux_definition() const
        {
            return m_geometry;
        }

        FluxDefinition<cfg>& flux_definition()
        {
            return m_geometry;
        }

        /**
         * The same scheme as a FluxBasedScheme whose flux function calls the kernel, with one call through a
         * std::function per interface. The scheme itself does not use it: where the flux tables do not apply it runs the legacy
         * traversal with the kernel called directly (see the Explicit application).
         */
        FluxBasedScheme<cfg, bdry_cfg> to_flux_based_scheme() const
        {
            FluxDefinition<cfg> definition = m_geometry;
            for (std::size_t d = 0; d < dim; ++d)
            {
                definition[d].cons_flux_function = make_cons_flux_function<cfg>(m_kernel, d);
                definition[d].flux_function      = nullptr;
            }
            FluxBasedScheme<cfg, bdry_cfg> scheme(definition);
            copy_flux_settings(scheme, *this);
            return scheme;
        }

        /**
         * Takes the name, the symmetry, the boundary and the finer level settings of another scheme.
         */
        template <class OtherKernel>
        void copy_settings_from(const FluxKernelScheme<cfg, bdry_cfg, OtherKernel>& other)
        {
            copy_flux_settings(*this, other);
        }

      private:

        Kernel m_kernel;
        FluxDefinition<cfg> m_geometry;
    };

    /**
     * Scheme of the flux kernel `kernel`, on the default stencil of each direction or on the one of `flux_definition`.
     */
    template <class cfg, class Kernel>
        requires(cfg::scheme_type == SchemeType::NonLinear
                 && flux_kernel<Kernel, typename cfg::input_field_t::value_type, cfg::stencil_size, cfg::dim>)
    auto make_flux_based_scheme(const Kernel& kernel, const FluxDefinition<cfg>& flux_definition = FluxDefinition<cfg>())
    {
        using bdry_cfg = BoundaryConfigFV<cfg::stencil_size / 2>;
        return FluxKernelScheme<cfg, bdry_cfg, Kernel>(kernel, flux_definition);
    }
}
