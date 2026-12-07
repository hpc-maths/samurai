// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <stdexcept>
#include <type_traits>

#include <fmt/format.h>

#include "../scaled_scheme_name.hpp"
#include "flux_function_kernel.hpp"
#include "flux_kernel.hpp"
#include "flux_kernel_scheme.hpp"

// The algebra of the schemes with a flux kernel: `scalar * scheme`, `-scheme`, `scheme1 + scheme2` and the type erasure of a
// kernel at the grain of a table, with the kernels they hold.
namespace samurai
{
    /**
     * `scalar * kernel`. It passes its direction on, so that the kernel it holds keeps its specialisation per direction.
     */
    template <class Kernel, std::size_t output_n_comp>
    class ScaledFluxKernel
    {
      public:

        ScaledFluxKernel(const Kernel& kernel, double scalar)
            : m_kernel(kernel)
            , m_scalar(scalar)
        {
        }

        template <class Direction, class Values, class T>
        void operator()(Direction direction, const Values& values, double h, T* flux) const
        {
            m_kernel(direction, values, h, flux);
            for (std::size_t c = 0; c < output_n_comp; ++c)
            {
                flux[c] *= m_scalar;
            }
        }

        template <std::size_t d, class T>
            requires detail::prepares_in_direction<Kernel, T, d>
        void prepare(flux_direction<d> direction, const T* input, std::size_t n_cells, T* buffer) const
        {
            m_kernel.prepare(direction, input, n_cells, buffer);
        }

      private:

        Kernel m_kernel;
        double m_scalar;
    };

    /**
     * `first + second`, which passes its direction on to both. Two kernels that prepare their values would need two buffers: only
     * kernels that read the input as it is can be added.
     */
    template <class First, class Second, std::size_t output_n_comp>
    class SumFluxKernel
    {
      public:

        SumFluxKernel(const First& first, const Second& second)
            : m_first(first)
            , m_second(second)
        {
        }

        template <class Direction, class Values, class T>
        void operator()(Direction direction, const Values& values, double h, T* flux) const
        {
            m_first(direction, values, h, flux);
            std::array<T, output_n_comp> other;
            m_second(direction, values, h, other.data());
            for (std::size_t c = 0; c < output_n_comp; ++c)
            {
                flux[c] += other[c];
            }
        }

      private:

        First m_first;
        Second m_second;
    };

    /**
     * A kernel of any type behind one type: the scheme runs the whole loop over the rows of a table through one
     * indirect call. Used to hold schemes whose kernels differ in a container, or to choose one at run time.
     * The table loop takes the direction as a value, since its std::function cannot be a template: it turns it into a
     * flux_direction once per table, before the loop, as the scheme of a typed kernel does.
     * Its operator() takes the raw values of the stencil and prepares them itself, which is slow: it is there for the
     * paths that do not run the table loop, and for composing. It holds one std::function per direction, each built with
     * its flux_direction, so that it passes its direction on to the kernel without a branch.
     */
    template <std::size_t dim, std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T>
    class ErasedFluxKernel
    {
      public:

        using table_function = std::function<void(std::span<const detail::FluxRow<S>>, std::size_t, const T*, std::size_t, T*)>;
        using point_function = std::function<void(const std::array<const T*, S>&, double, T*)>;

        template <class Kernel>
            requires(flux_kernel<Kernel, T, S, dim> && !std::is_same_v<std::remove_cvref_t<Kernel>, ErasedFluxKernel>)
        explicit ErasedFluxKernel(Kernel kernel)
            : m_table(
                  [kernel](std::span<const detail::FluxRow<S>> rows, std::size_t d, const T* input, std::size_t n_cells, T* output)
                  {
                      detail::run_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input, n_cells, output);
                  })
            , m_point(make_point_functions(kernel, std::make_index_sequence<dim>{}))
        {
        }

        template <std::size_t d>
        void operator()(flux_direction<d>, const std::array<const T*, S>& raw, double h, T* flux) const
        {
            m_point[d](raw, h, flux);
        }

        void run(std::span<const detail::FluxRow<S>> rows, std::size_t d, const T* input, std::size_t n_cells, T* output) const
        {
            m_table(rows, d, input, n_cells, output);
        }

      private:

        template <class Kernel, std::size_t... d>
        static std::array<point_function, dim> make_point_functions(const Kernel& kernel, std::index_sequence<d...>)
        {
            return {point_function(
                [kernel](const std::array<const T*, S>& raw, double h, T* flux)
                {
                    detail::call_flux_kernel<dim, S, n_comp>(kernel, flux_direction<d>{}, raw, h, flux);
                })...};
        }

        table_function m_table;
        std::array<point_function, dim> m_point;
    };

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
        static_assert(!preparing_flux_kernel<Kernel1, value_type, cfg::dim> && !preparing_flux_kernel<Kernel2, value_type, cfg::dim>,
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
