// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <iostream>
#include <string>

#include "../../../arguments.hpp"

namespace samurai
{
    /**
     * Whether the interfaces of the boundary of the domain contribute to a flux-based scheme (they do by default).
     * Common to the flux-based schemes of all types.
     */
    class BoundaryFluxSettings
    {
      public:

        void include_boundary_fluxes(bool include)
        {
            m_include_boundary_fluxes = include;
        }

        bool include_boundary_fluxes() const
        {
            return m_include_boundary_fluxes;
        }

      private:

        bool m_include_boundary_fluxes = true;
    };

    /**
     * Why the flux tables are not used by a direction of a scheme (see FluxTablesReport).
     */
    enum class FluxTablesFallback
    {
        none,                     // they are used
        not_requested,            // the scheme does not ask for them (see use_flux_tables())
        unsupported_fields,       // the fields are not stored by cells in xtensor containers
        parameter_field,          // the scheme has a parameter field
        finer_level_flux,         // the scheme asks for fluxes at finer levels with an odd stencil, or with copied values
                                  // (prediction radius 0 and at most 4 cells): the tables do not compute them
        periodic_direction,       // the mesh is periodic in this direction
        stencil_too_large,        // the stencil radius of the scheme exceeds the max stencil radius of the mesh
        prediction_beyond_ghosts, // the coarse cells read by the fluxes at finer levels reach beyond the ghost width
        non_conservative_flux,    // the flux of this direction is given by a non-conservative function
        no_flux_function          // the direction has no flux function
    };

    inline const char* to_string(FluxTablesFallback reason)
    {
        switch (reason)
        {
            case FluxTablesFallback::none:
                return "none";
            case FluxTablesFallback::not_requested:
                return "the scheme does not ask for them";
            case FluxTablesFallback::unsupported_fields:
                return "the fields are not stored by cells in xtensor containers";
            case FluxTablesFallback::parameter_field:
                return "the scheme has a parameter field";
            case FluxTablesFallback::finer_level_flux:
                return "the fluxes at finer levels of this scheme are not computed by the tables (odd stencil, or copied values)";
            case FluxTablesFallback::periodic_direction:
                return "the mesh is periodic in this direction";
            case FluxTablesFallback::stencil_too_large:
                return "the stencil is larger than the ghost width of the mesh";
            case FluxTablesFallback::prediction_beyond_ghosts:
                return "the coarse cells read by the fluxes at finer levels reach beyond the ghost width of the mesh";
            case FluxTablesFallback::non_conservative_flux:
                return "the flux of this direction is a non-conservative function";
            case FluxTablesFallback::no_flux_function:
                return "this direction has no flux function";
        }
        return "";
    }

    /**
     * What the last application of a scheme did in one direction, with respect to the flux tables:
     *   - `requested`: the scheme asks for them;
     *   - `applicable`: nothing in the scheme or in the mesh prevents them (`reason` is then none or not_requested);
     *   - `used`: this direction was evaluated from the tables, i.e. requested and applicable.
     * When they are not used, `reason` says why and the direction ran on the legacy path, with the same result.
     */
    struct FluxTablesReport
    {
        bool requested            = false;
        bool applicable           = false;
        bool used                 = false;
        FluxTablesFallback reason = FluxTablesFallback::not_requested;
    };

    /**
     * Settings of the non-linear conservative flux-based schemes (FluxBasedScheme and FluxKernelScheme): the fluxes at
     * finer levels, the flux tables and their report. The boundary fluxes are in BoundaryFluxSettings, the boundary
     * conditions come from FVScheme.
     */
    template <std::size_t dim, std::size_t stencil_size>
    class NonLinearFluxSettings
    {
      public:

        /**
         * Evaluates the fluxes of the scheme from flux tables, recorded once per mesh, instead of traversing the set
         * expressions of the interfaces at each call. In sequential, the result is the same bit for bit; with OpenMP, the
         * legacy traversal adds the contributions of a cell in an order of its own, and the results differ by round-off.
         *
         * A scheme with a flux kernel asks for them by default; a FluxBasedScheme does not, because its flux function is
         * then called with the cells of the StencilData left empty: a flux that reads the coordinates or the level of its
         * cells cannot use the tables. They are not used, even if asked for, in a direction where something prevents them
         * (see FluxTablesFallback), and use_flux_tables(false) runs the legacy traversal, for instance to compare both.
         */
        void use_flux_tables(bool use = true)
        {
            m_flux_tables = use;
        }

        bool flux_tables_requested() const
        {
            return m_flux_tables;
        }

        /**
         * The level at which the fluxes are computed: 0 at the level of the interface, k > 0 at k levels finer (at most the
         * max level of the mesh), -1 at the max level. Starts from the option --finer-level-flux.
         */
        int finer_level_flux() const
        {
            return m_finer_level_flux;
        }

        int& finer_level_flux()
        {
            return m_finer_level_flux;
        }

        bool enable_finer_level_flux() const
        {
            return m_finer_level_flux != 0;
        }

        void enable_max_level_flux(bool enable)
        {
            if (enable && dim > 1 && stencil_size > 4 && !args::refine_boundary) // cppcheck-suppress knownConditionTrueFalse
            {
                std::cerr << "Warning: for stencils larger than 4, computing fluxes at max_level may cause issues close to the boundary."
                          << std::endl;
            }
            m_finer_level_flux = enable ? -1 : 0;
        }

        bool enable_max_level_flux() const
        {
            return m_finer_level_flux == -1;
        }

        /**
         * What the last application of the scheme did in the direction d with the flux tables.
         */
        const FluxTablesReport& flux_tables_report(std::size_t d) const
        {
            return m_report[d];
        }

        /**
         * Prints once, on the standard error, why a direction that asks for the flux tables runs without them.
         */
        void warn_on_flux_tables_fallback(bool warn = true)
        {
            m_warn = warn;
        }

        bool warns_on_flux_tables_fallback() const
        {
            return m_warn;
        }

        /**
         * Records the outcome of the direction d (called by the explicit application).
         */
        void record_flux_tables_report(std::size_t d, const FluxTablesReport& report, const std::string& name)
        {
            if (m_warn && report.requested && !report.used && (!m_warned[d] || m_report[d].reason != report.reason))
            {
                std::cerr << "Warning: the scheme '" << name << "' runs without flux tables in the direction " << d << ": "
                          << to_string(report.reason) << "." << std::endl;
                m_warned[d] = true;
            }
            m_report[d] = report;
        }

        /**
         * Takes the settings of another scheme of the same family.
         */
        template <class Other>
        void copy_nonlinear_settings_from(const Other& other)
        {
            m_finer_level_flux = other.finer_level_flux();
            m_flux_tables      = other.flux_tables_requested();
            m_warn             = other.warns_on_flux_tables_fallback();
        }

      protected:

        explicit NonLinearFluxSettings(bool use_flux_tables = false)
            : m_flux_tables(use_flux_tables)
        {
        }

        int m_finer_level_flux = args::finer_level_flux;

      private:

        bool m_flux_tables;
        bool m_warn = false;
        std::array<FluxTablesReport, dim> m_report{};
        std::array<bool, dim> m_warned{};
    };

    /**
     * Gives `destination` the settings of `source`, two non-linear conservative schemes (FluxBasedScheme or FluxKernelScheme,
     * in either direction): name, symmetry, boundary fluxes, fluxes at finer levels, flux tables and the warning on a fallback
     * of the flux tables. The boundary conditions and the flux definition are not copied.
     */
    template <class Destination, class Source>
    void copy_flux_settings(Destination& destination, const Source& source)
    {
        destination.set_name(source.name());
        destination.is_symmetric(source.is_symmetric());
        destination.is_spd(source.is_spd());
        destination.include_boundary_fluxes(source.include_boundary_fluxes());
        destination.copy_nonlinear_settings_from(source);
    }
}
