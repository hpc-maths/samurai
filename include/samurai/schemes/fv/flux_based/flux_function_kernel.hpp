// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <type_traits>
#include <vector>

#include "../../../arguments.hpp"
#include "../../../field/concepts.hpp"
#include "../../../samurai_config.hpp"
#include "../../../stencil.hpp"
#include "../../../tables/entry_table.hpp"
#include "conservative_flux_settings.hpp"
#include "finer_level_prediction.hpp"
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
            static constexpr std::size_t dim        = cfg::dim;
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

        // The prediction stencil radius of the mesh of a scheme
        template <class cfg>
        inline constexpr auto prediction_radius_of = static_cast<std::size_t>(cfg::input_field_t::mesh_t::config_t::prediction_stencil_radius);

        // Whether the flux tables can compute the fluxes at finer levels of the scheme: whenever they are implemented (see
        // finer_level_flux_implemented), with predicted or copied values.
        template <class cfg>
        constexpr bool finer_level_flux_tables_supported()
        {
            return flux_tables_supported<cfg>() && finer_level_flux_implemented<cfg::stencil_size, prediction_radius_of<cfg>>;
        }

        // Whether the fluxes at finer levels of the scheme predict the fine stencil values, instead of copying them.
        template <class cfg>
        inline constexpr bool finer_level_values_predicted = !finer_level_values_copied<cfg::stencil_size, prediction_radius_of<cfg>>;

        // The predictions of the fluxes at finer levels of the direction d on `mesh`, indexed by delta_l (the first one, of
        // delta_l = 0, is not used); none when the values are copied. Their coefficients are built here: once per evaluation
        // of a direction.
        template <class cfg, class Mesh>
        auto finer_level_predictions(const Mesh& mesh, int finer_level_flux, std::size_t d)
        {
            using prediction_t = FinerLevelPrediction<cfg::dim, cfg::stencil_size, prediction_radius_of<cfg>>;
            if constexpr (finer_level_values_predicted<cfg>)
            {
                return finer_level_items<prediction_t>(d, finer_level_max_delta(mesh, finer_level_flux));
            }
            else
            {
                return std::vector<prediction_t>{};
            }
        }

        // Whether the coarse boxes (FinerLevelBox, or the FinerLevelPrediction that hold them) lie within the ghost width of
        // the mesh around the interface: in the direction d, as a stencil of 2 * ghost_width cells would; in the other
        // directions, within ghost_width cells.
        template <class Box>
        bool finer_level_boxes_within_ghosts(const std::vector<Box>& boxes, std::size_t d, int ghost_width)
        {
            for (std::size_t delta_l = 1; delta_l < boxes.size(); ++delta_l)
            {
                const auto& offset    = boxes[delta_l].box_offset();
                const auto& box_shape = boxes[delta_l].box_shape();
                for (std::size_t k = 0; k < offset.size(); ++k)
                {
                    const int last = offset[k] + static_cast<int>(box_shape[k]) - 1;
                    if (offset[k] < -ghost_width || last > (k == d ? ghost_width - 1 : ghost_width))
                    {
                        return false;
                    }
                }
            }
            return true;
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
     * It holds no state of its own, so that it can be called concurrently.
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
        {
        }

        // Forced inline: the loop over a table has one copy per direction, and the call would otherwise stay out of line.
        SAMURAI_ALWAYS_INLINE void operator()(std::size_t, const std::array<const T*, traits::stencil>& values, double h, T* flux) const
        {
            // The cells are left empty. One array per thread, not one per call: building the cells costs about 20 % of a call.
            thread_local StencilCells<cfg> cells{};
            StencilData<cfg> data(cells);
            StencilValues<cfg> stencil_values; // every value is assigned below
            FluxValue<cfg> flux_value{};
            for (std::size_t s = 0; s < traits::stencil; ++s)
            {
                if constexpr (cfg::input_field_t::is_scalar)
                {
                    stencil_values[s] = values[s][0];
                }
                else
                {
                    for (std::size_t c = 0; c < traits::n_comp; ++c)
                    {
                        stencil_values[s](c) = values[s][c];
                    }
                }
            }
            data.cell_length = h;
            (*m_function)(flux_value, data, stencil_values);
            for (std::size_t c = 0; c < traits::out_n_comp; ++c)
            {
                if constexpr (cfg::output_field_t::is_scalar)
                {
                    flux[c] = flux_value;
                }
                else
                {
                    flux[c] = flux_value(static_cast<flux_index_type>(c));
                }
            }
        }

      private:

        const func_t* m_function;
    };

    /**
     * A flux kernel as the flux function of a FluxBasedScheme for the direction d, called without a std::function by the
     * legacy iteration over the interfaces (see FluxBasedScheme::for_each_interior_interface_with()). It has the signature
     * of FluxDefinition::flux_func, and gives the conservative flux on the side 0 and its opposite on the side 1, as
     * FluxDefinition::flux_function_as_conservative() does. Its direction is a template parameter: the scheme turns the
     * direction it evaluates into a flux_direction once, before the traversal, and each call passes it on to the kernel
     * without a branch, as the table loop does. A kernel that prepares its values gets each stencil cell prepared on its own.
     */
    template <class cfg, class Kernel, std::size_t d>
    class KernelFluxFunction
    {
        using traits = detail::flux_kernel_traits<cfg>;
        using T      = typename traits::value_type;

        static_assert(d < traits::dim, "The direction of a flux function is one of the directions of the scheme.");

      public:

        KernelFluxFunction(const Kernel& kernel, flux_direction<d>)
            : m_kernel(&kernel)
        {
        }

        void conservative(FluxValue<cfg>& flux, const StencilData<cfg>& data, const StencilValues<cfg>& values) const
        {
            std::array<std::array<T, traits::n_comp>, traits::stencil> raw;
            std::array<const T*, traits::stencil> pointers;
            for (std::size_t s = 0; s < traits::stencil; ++s)
            {
                for (std::size_t c = 0; c < traits::n_comp; ++c)
                {
                    if constexpr (cfg::input_field_t::is_scalar)
                    {
                        raw[s][c] = values[s];
                    }
                    else
                    {
                        raw[s][c] = values[s](c);
                    }
                }
                pointers[s] = raw[s].data();
            }
            std::array<T, traits::out_n_comp> result;
            detail::call_flux_kernel<traits::dim, traits::stencil, traits::n_comp>(*m_kernel,
                                                                                   flux_direction<d>{},
                                                                                   pointers,
                                                                                   data.cell_length,
                                                                                   result.data());
            for (std::size_t c = 0; c < traits::out_n_comp; ++c)
            {
                if constexpr (cfg::output_field_t::is_scalar)
                {
                    flux = result[c];
                }
                else
                {
                    flux(static_cast<flux_index_type>(c)) = result[c];
                }
            }
        }

        void operator()(FluxValuePair<cfg>& fluxes, const StencilData<cfg>& data, const StencilValues<cfg>& values) const
        {
            conservative(fluxes[0], data, values);
            fluxes[1] = -fluxes[0];
        }

      private:

        const Kernel* m_kernel;
    };

    namespace detail
    {
        /**
         * Why the flux tables cannot evaluate the direction d of a scheme of configuration cfg on this mesh, none if they
         * can: no periodicity in this direction, no parameter field, a stencil radius within the max stencil radius of the mesh (the check
         * of the explicit application, which the tables bypass) and, with fluxes at finer levels, a scheme whose fluxes at
         * finer levels are implemented (see finer_level_flux_tables_supported()) and, when they predict the fine stencil values,
         * coarse boxes within the ghost width.
         * The other directions are not concerned by the periodicity of this one.
         * `finer_level_flux` is the setting of the scheme.
         */
        template <class cfg, class Mesh>
        FluxTablesFallback flux_tables_fallback(const Mesh& mesh, int finer_level_flux, std::size_t d)
        {
            if constexpr (!flux_tables_supported<cfg>())
            {
                return FluxTablesFallback::unsupported_fields;
            }
            else if constexpr (cfg::has_parameter_field)
            {
                return FluxTablesFallback::parameter_field;
            }
            else
            {
                if constexpr (!finer_level_flux_tables_supported<cfg>())
                {
                    if (finer_level_flux != 0)
                    {
                        return FluxTablesFallback::finer_level_flux;
                    }
                }
                if (mesh.periodicity()[d])
                {
                    return FluxTablesFallback::periodic_direction;
                }
                if (static_cast<int>(cfg::stencil_size) > static_cast<int>(mesh.cfg().max_stencil_size()))
                {
                    return FluxTablesFallback::stencil_too_large;
                }
                if constexpr (finer_level_flux_tables_supported<cfg>() && finer_level_values_predicted<cfg>)
                {
                    // The geometry of the boxes only: the coefficients of the predictions are built by apply_flux_tables().
                    using box_t = FinerLevelBox<cfg::dim, cfg::stencil_size, prediction_radius_of<cfg>>;
                    if (finer_level_flux != 0
                        && !finer_level_boxes_within_ghosts(finer_level_items<box_t>(d, finer_level_max_delta(mesh, finer_level_flux)),
                                                            d,
                                                            mesh.cfg().ghost_width()))
                    {
                        return FluxTablesFallback::prediction_beyond_ghosts;
                    }
                }
                return FluxTablesFallback::none;
            }
        }

        /**
         * The report of a direction: `requested` is whether the scheme asks for the tables, `blocker` what prevents them
         * (none if nothing).
         */
        inline FluxTablesReport make_flux_tables_report(bool requested, FluxTablesFallback blocker)
        {
            FluxTablesReport report;
            report.requested  = requested;
            report.applicable = blocker == FluxTablesFallback::none;
            report.used       = report.requested && report.applicable;
            report.reason     = report.used ? FluxTablesFallback::none : (requested ? blocker : FluxTablesFallback::not_requested);
            return report;
        }

        /**
         * Adds to `output` the contributions of the fluxes of the direction d, computed by `kernel` on the
         * rows of the flux table of `input`'s mesh, `finer_level_flux` levels finer (see FluxBasedScheme). The ghosts of
         * `input` are up to date and the boundary conditions of the direction applied.
         */
        template <class cfg, class Kernel, class Stencil, class InputField, class OutputField>
        void apply_flux_tables(const Kernel& kernel,
                               const Stencil& stencil,
                               bool include_boundary_fluxes,
                               int finer_level_flux,
                               std::size_t d,
                               InputField& input,
                               OutputField& output)
        {
            using traits = flux_kernel_traits<cfg>;
            using T      = typename traits::value_type;

            const auto& mesh = input.mesh();
            if (finer_level_flux == 0)
            {
                const auto key = make_flux_rows_key(d, stencil, include_boundary_fluxes);
                with_flux_rows(mesh,
                               key,
                               [&](std::span<const FluxRow<traits::stencil>> flux_rows, std::span<const std::size_t>)
                               {
                                   dispatch_flux_rows<traits::dim, traits::stencil, traits::n_comp, traits::out_n_comp>(
                                       kernel,
                                       flux_rows,
                                       d,
                                       static_cast<const T*>(input.data()),
                                       stored_cells(input),
                                       output.data());
                               });
            }
            else if constexpr (finer_level_flux_tables_supported<cfg>())
            {
                const auto key = make_finer_flux_rows_key<prediction_radius_of<cfg>>(d, stencil, include_boundary_fluxes, finer_level_flux);
                // Built once for the direction, before the table: recording it needs the geometry of the boxes only.
                const auto predictions = finer_level_predictions<cfg>(mesh, finer_level_flux, d);
                with_flux_rows(mesh,
                               key,
                               [&](std::span<const FinerFluxRow<traits::stencil>> flux_rows, std::span<const std::size_t> pool)
                               {
                                   run_finer_flux_rows<traits::dim, traits::stencil, traits::n_comp, traits::out_n_comp>(
                                       kernel,
                                       flux_rows,
                                       pool,
                                       predictions,
                                       d,
                                       static_cast<const T*>(input.data()),
                                       output.data());
                               });
            }
            else
            {
                assert(false && "the flux tables do not compute the fluxes at finer levels of this scheme");
            }
            output.ghosts_updated() = false;
        }
    }
}
