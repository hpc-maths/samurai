// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cassert>
#include <iomanip>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>

#include <fmt/format.h>

#include "../../explicit_scheme.hpp"
#include "../FV_scheme.hpp"
#include "../explicit_FV_scheme.hpp"
#include "explicit_flux_based_scheme__nonlin.hpp"
#include "flux_based_scheme__nonlin.hpp"
#include "flux_function_kernel.hpp"
#include "flux_kernel.hpp"
#include "flux_kernel_algebra.hpp"

namespace samurai
{
    /**
     * A flux kernel as a conservative flux function of a FluxDefinition, for the direction d: for the paths that
     * do not run the table loop.
     */
    template <class cfg, class Kernel>
    typename NormalFluxDefinition<cfg>::cons_flux_func make_cons_flux_function(const Kernel& kernel, std::size_t d)
    {
        return [kernel, d](FluxValue<cfg>& flux, const StencilData<cfg>& data, const StencilValues<cfg>& values)
        {
            KernelFluxFunction<cfg, Kernel>(kernel, d).conservative(flux, data, values);
        };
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
     * The tables are decided per direction: a direction where they do not apply (fluxes at finer levels, periodicity in this
     * direction, parameter field, fields in another container than xtensor's, a stencil larger than the ghost width of the
     * mesh) runs the kernel on the legacy traversal of the interfaces, called directly and not through a std::function,
     * while the other directions use the tables. flux_tables_report(d) says what the last application did and why
     * (see NonLinearFluxSettings), and warn_on_flux_tables_fallback() prints it once.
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
                make_explicit(legacy).apply_legacy(d, output_field, input_field, KernelFluxFunction<cfg, Kernel>(scheme().kernel(), d));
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

    /**
     * The same scheme with its kernel behind one type, whatever the kernel: for a container of schemes or a choice made
     * at run time. The whole loop over the interfaces of a table is behind one indirect call.
     */
    template <class cfg, class bdry_cfg, class Kernel>
    auto erase_flux_kernel(const FluxKernelScheme<cfg, bdry_cfg, Kernel>& scheme)
    {
        using traits = detail::flux_kernel_traits<cfg>;
        using erased = ErasedFluxKernel<traits::dim, traits::stencil, traits::n_comp, traits::out_n_comp, typename traits::value_type>;

        FluxKernelScheme<cfg, bdry_cfg, erased> result(erased(scheme.kernel()), scheme.flux_definition());
        result.copy_settings_from(scheme);
        return result;
    }

    namespace detail
    {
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

    /**
     * `scalar * scheme`: a scheme whose kernel is the scaled kernel.
     */
    template <class cfg, class bdry_cfg, class Kernel>
    auto operator*(double scalar, const FluxKernelScheme<cfg, bdry_cfg, Kernel>& scheme)
    {
        using scaled = ScaledFluxKernel<Kernel, cfg::output_field_t::n_comp>;

        FluxKernelScheme<cfg, bdry_cfg, scaled> result(scaled(scheme.kernel(), scalar), scheme.flux_definition());
        result.copy_settings_from(scheme);
        result.is_spd(scheme.is_spd() && scalar != 0);
        result.set_name(detail::scaled_scheme_name(scalar, scheme.name()));
        return result;
    }

    template <class cfg, class bdry_cfg, class Kernel>
    auto operator-(const FluxKernelScheme<cfg, bdry_cfg, Kernel>& scheme)
    {
        return (-1) * scheme;
    }

    namespace detail
    {
        // Throws if two schemes differ in a setting that changes the evaluation: the sum has one of each, so it would not be
        // the sum of the results.
        template <class Scheme1, class Scheme2>
        void check_same_flux_settings(const Scheme1& first, const Scheme2& second)
        {
            if (first.include_boundary_fluxes() != second.include_boundary_fluxes())
            {
                throw std::invalid_argument(fmt::format("Cannot add two schemes with a flux kernel: include_boundary_fluxes() is {} for '{}' "
                                                        "and {} for '{}'.",
                                                        first.include_boundary_fluxes(),
                                                        first.name(),
                                                        second.include_boundary_fluxes(),
                                                        second.name()));
            }
            if (first.finer_level_flux() != second.finer_level_flux())
            {
                throw std::invalid_argument(fmt::format("Cannot add two schemes with a flux kernel: finer_level_flux() is {} for '{}' and "
                                                        "{} for '{}'.",
                                                        first.finer_level_flux(),
                                                        first.name(),
                                                        second.finer_level_flux(),
                                                        second.name()));
            }
        }

        // Throws if two flux definitions differ in the direction or in the stencil of some direction.
        template <class cfg>
        void check_same_flux_geometry(const FluxDefinition<cfg>& first, const FluxDefinition<cfg>& second)
        {
            for (std::size_t d = 0; d < cfg::dim; ++d)
            {
                if (!std::equal(first[d].direction.begin(), first[d].direction.end(), second[d].direction.begin()))
                {
                    throw std::invalid_argument(fmt::format("Cannot add two schemes with a flux kernel: their directions differ in the "
                                                            "direction {}.",
                                                            d));
                }
                const auto key_first  = make_flux_rows_key(d, first[d].stencil, true);
                const auto key_second = make_flux_rows_key(d, second[d].stencil, true);
                if (key_first.stencil != key_second.stencil)
                {
                    throw std::invalid_argument(fmt::format("Cannot add two schemes with a flux kernel: their stencils differ in the "
                                                            "direction {}. The sum reads the cells of the stencil of the first scheme, so "
                                                            "the second kernel would read the wrong values.",
                                                            d));
                }
            }
        }
    }

    /**
     * `scheme1 + scheme2`, of the same configuration: a scheme whose kernel is the sum of the kernels. Both schemes must have
     * the same direction and the same stencil in every direction, since the sum reads the cells of one stencil and gives the
     * same values to both kernels, and the same `include_boundary_fluxes()` and `finer_level_flux()`, since the sum has one of
     * each: otherwise it throws `std::invalid_argument`. Kernels that prepare their values cannot be added.
     */
    template <class cfg, class bdry_cfg, class Kernel1, class Kernel2>
    auto operator+(const FluxKernelScheme<cfg, bdry_cfg, Kernel1>& scheme1, const FluxKernelScheme<cfg, bdry_cfg, Kernel2>& scheme2)
    {
        using value_type = typename cfg::input_field_t::value_type;
        static_assert(!preparing_flux_kernel<Kernel1, value_type> && !preparing_flux_kernel<Kernel2, value_type>,
                      "Flux kernels that prepare their values cannot be added: they would need one buffer each.");
        using sum = SumFluxKernel<Kernel1, Kernel2, cfg::output_field_t::n_comp>;

        detail::check_same_flux_geometry<cfg>(scheme1.flux_definition(), scheme2.flux_definition());
        detail::check_same_flux_settings(scheme1, scheme2);

        FluxKernelScheme<cfg, bdry_cfg, sum> result(sum(scheme1.kernel(), scheme2.kernel()), scheme1.flux_definition());
        result.copy_settings_from(scheme1);
        result.set_name(scheme1.name() + " + " + scheme2.name());
        result.is_symmetric(scheme1.is_symmetric() && scheme2.is_symmetric());
        result.is_spd(scheme1.is_spd() && scheme2.is_spd());
        return result;
    }
}
