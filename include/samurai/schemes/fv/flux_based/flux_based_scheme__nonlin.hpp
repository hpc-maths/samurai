// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once
#include "../../../field/concepts.hpp"
#include "finer_level_prediction.hpp"
#include "flux_based_scheme.hpp"
#include "flux_levels.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <limits>
#include <span>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <stdexcept>

namespace samurai
{
    namespace detail
    {
        template <bool enable_finer_level_flux>
        SAMURAI_INLINE auto get_dest_level(std::size_t level, int finer_level_flux, std::size_t max_level)
        {
            if constexpr (enable_finer_level_flux)
            {
                return finer_level_flux < 0 ? max_level : std::min(level + static_cast<std::size_t>(finer_level_flux), max_level);
            }
            else
            {
                return level;
            }
        }
    }

    /**
     * Specialization of @ref FluxBasedScheme for non-linear schemes.
     */
    template <class cfg, class bdry_cfg>
    class FluxBasedScheme<cfg, bdry_cfg, std::enable_if_t<cfg::scheme_type == SchemeType::NonLinear>>
        : public FluxBasedSchemeBase<cfg, bdry_cfg>,
          public NonLinearFluxSettings<cfg::dim, cfg::stencil_size>
    {
      public:

        using base_class = FluxBasedSchemeBase<cfg, bdry_cfg>;

        using base_class::dim;
        using base_class::n_comp;
        using base_class::output_n_comp;
        using size_type = typename base_class::size_type;

        using typename base_class::field_value_type;
        using typename base_class::input_field_t;
        using typename base_class::mesh_id_t;
        using typename base_class::mesh_t;
        using typename base_class::output_field_t;

        using interval_t       = typename mesh_t::interval_t;
        using interval_value_t = typename interval_t::value_t;

        static constexpr std::size_t stencil_size = cfg::stencil_size;

        using base_class::base_class;
        using base_class::flux_definition;
        using base_class::include_boundary_fluxes;

      private:

        using NonLinearFluxSettings<cfg::dim, cfg::stencil_size>::m_finer_level_flux;

      public:

        /**
         * The flux function the traversal of the interfaces calls in the direction d: the non-conservative one if there is
         * one, otherwise the conservative one as a pair of opposite fluxes; empty if there is neither.
         */
        auto applied_flux_function(std::size_t d) const
        {
            const auto& flux_def = flux_definition()[d];
            return flux_def.flux_function ? flux_def.flux_function : flux_def.flux_function_as_conservative();
        }

      private:

        using base_class::h_factor;

      public:

        SAMURAI_INLINE field_value_type flux_value_cmpnent(const FluxValue<cfg>& flux_value, [[maybe_unused]] size_type field_i) const
        {
            if constexpr (scalar_field<output_field_t>)
            {
                return flux_value;
            }
            else
            {
                return flux_value(static_cast<flux_index_type>(field_i));
            }
        }

      private:

        static constexpr auto prediction_radius = static_cast<std::size_t>(mesh_t::config_t::prediction_stencil_radius);

        // With a prediction stencil radius of 0 and at most 4 cells, the fluxes at finer levels copy the values of the coarse
        // stencil (see detail::finer_level_values_copied); they predict them otherwise.
        static constexpr bool copies_coarse_values = detail::finer_level_values_copied<stencil_size, prediction_radius>;

        using prediction_t = detail::FinerLevelPrediction<dim, stencil_size, prediction_radius>;

        /**
         * We store here everything that we compute only once per level
         */
        template <bool enable_finer_level_flux>
        struct FluxParameters
        {
            std::size_t flux_direction = 0;
            std::size_t max_level      = 0;
            std::size_t level          = 0;
            std::size_t delta_l        = 0;
            double left_factor         = 0;
            double right_factor        = 0;
            double cell_length         = 0; // cell length at the level where the flux is computed
            int finer_level_flux       = 0; // this is the number of levels to go up to compute the flux
            std::size_t n_fine_fluxes  = 0; // number of fluxes at max_level to sum up together, or 1 if enable_max_finer_flux=false

            // The predictions of the direction, indexed by delta_l, built once per traversal (see detail::finer_level_items),
            // and the one of the level, set when delta_l > 0 and the values are predicted.
            std::vector<prediction_t> predictions;
            const prediction_t* prediction = nullptr;

            void set_level(std::size_t l)
            {
                assert(l <= max_level);
                level         = l;
                delta_l       = detail::finer_level_delta(l, finer_level_flux, max_level);
                n_fine_fluxes = (1 << ((dim - 1) * delta_l));

                if constexpr (enable_finer_level_flux && !copies_coarse_values)
                {
                    prediction = delta_l > 0 ? &predictions[delta_l] : nullptr;
                }
            }
        };

        SAMURAI_INLINE void
        copy_stencil_values(const input_field_t& field, const StencilCells<cfg>& cells, StencilValues<cfg>& stencil_values) const
        {
            for (std::size_t s = 0; s < stencil_size; ++s)
            {
                stencil_values[s] = field[cells[s]];
            }
        }

        // The rows of the coarse boxes of the `n_interfaces` interfaces of an interval, `cells` being
        // the stencil of the first one: the storage index of the first cell of each row, x fastest.
        // The interfaces advance along x, so they share these rows: the box of the interface ii
        // starts ii cells further on each row. The rows are looked up once for the whole interval.
        // The storage index of a cell is this offset plus its x: the offset of the interval of the mesh that holds the
        // cells `row_interval` of the row `index` (index[0] is ignored).
        static auto storage_offset(const input_field_t& field,
                                   std::size_t level,
                                   const interval_t& row_interval,
                                   const std::array<interval_value_t, dim>& index)
        {
            return [&]<std::size_t... K>(std::index_sequence<K...>)
            {
                return field.get_interval(level, row_interval, index[K + 1]...).index;
            }(std::make_index_sequence<dim - 1>{});
        }

        static void find_coarse_box_rows(const prediction_t& prediction,
                                         std::size_t level,
                                         const StencilCells<cfg>& cells,
                                         const input_field_t& field,
                                         std::size_t n_interfaces,
                                         std::vector<std::size_t>& rows)
        {
            // The first cell of the box: the cell right of the interface, the cell 0 of the prediction, shifted by its offset
            const auto& right = cells[stencil_size / 2].indices;
            std::array<interval_value_t, dim> lo;
            for (std::size_t k = 0; k < dim; ++k)
            {
                lo[k] = right[k] + prediction.box_offset()[k];
            }
            const auto& n = prediction.box_shape();

            rows.resize(prediction.box_rows());
            const interval_t row_interval{lo[0], lo[0] + static_cast<interval_value_t>(n[0] + n_interfaces - 1)};
            for (std::size_t i_row = 0; i_row < rows.size(); ++i_row)
            {
                std::array<interval_value_t, dim> index = lo;
                for (std::size_t k = 1, rest = i_row; k < dim; ++k)
                {
                    index[k] += static_cast<interval_value_t>(rest % n[k]);
                    rest /= n[k];
                }
                rows[i_row] = static_cast<std::size_t>(storage_offset(field, level, row_interval, index) + lo[0]);
            }
        }

        // Adds the flux of a fine interface to the sum of the fine fluxes of an interface (see
        // detail::evaluate_and_sum_fine_fluxes()).
        SAMURAI_ALWAYS_INLINE static void add_fine_flux(FluxValuePair<cfg>& sum, const FluxValuePair<cfg>& fine_flux)
        {
            sum[0] += fine_flux[0];
            sum[1] += fine_flux[1];
        }

        // The flux of the fine interface f of an interface (see detail::evaluate_and_sum_fine_fluxes()): the flux function on
        // its predicted stencil values `fine[f]`, or on the values of the stencil when they are not predicted (`fine` null). A
        // function object rather than a lambda, always inlined: gcc leaves the lambda as a call, and the traversal with a flux
        // kernel up to 10 % slower.
        template <class FluxFunction>
        struct FineFluxOf
        {
            const FluxFunction& flux_function;
            const StencilData<cfg>& data;
            const StencilValues<cfg>* fine;
            const StencilValues<cfg>& stencil_values;

            SAMURAI_ALWAYS_INLINE void operator()(std::size_t f, FluxValuePair<cfg>& flux) const
            {
                flux_function(flux, data, fine != nullptr ? fine[f] : stencil_values);
            }
        };

        template <bool enable_finer_level_flux, class InterfaceIterator, class StencilIterator, class FluxFunction, class Func>
        void process_interior_interfaces(const FluxParameters<enable_finer_level_flux>& flux_params,
                                         InterfaceIterator& interface_it,
                                         StencilIterator& comput_stencil_it,
                                         const FluxFunction& flux_function,
                                         const input_field_t& field,
                                         Func&& apply_contrib)
        {
            StencilValues<cfg> stencil_values;
            FluxValuePair<cfg> flux_sum;
            FluxValuePair<cfg> fine_flux;
            StencilData<cfg> data(comput_stencil_it.cells());

            data.cell_length = flux_params.cell_length;

            // The fine stencil values are predicted when delta_l > 0, unless they are copied
            const bool predicted = enable_finer_level_flux && !copies_coarse_values && flux_params.delta_l > 0;

            // The stencil values of the fine fluxes of an interface, [fine flux][stencil cell][component] as with
            // detail::FineStencilValues, written by the prediction directly as the flux function takes them: through a copy,
            // the traversal of the 2D WENO5 Burgers demo is 4 % slower.
            thread_local std::vector<StencilValues<cfg>> fine_stencils;
            thread_local std::vector<std::size_t> box_rows; // see find_coarse_box_rows()
            if constexpr (enable_finer_level_flux && !copies_coarse_values)
            {
                if (predicted)
                {
                    fine_stencils.resize(flux_params.n_fine_fluxes);
                    find_coarse_box_rows(*flux_params.prediction,
                                         flux_params.level,
                                         comput_stencil_it.cells(),
                                         field,
                                         comput_stencil_it.interval().size(),
                                         box_rows);
                }
            }

            for (std::size_t ii = 0; ii < comput_stencil_it.interval().size(); ++ii)
            {
                if constexpr (enable_finer_level_flux && !copies_coarse_values)
                {
                    if (predicted)
                    {
                        flux_params.prediction->template predict_fine_stencils<field_value_type, n_comp>(
                            std::span<const std::size_t>(box_rows),
                            ii,
                            [&](std::size_t index, [[maybe_unused]] std::size_t c)
                            {
                                if constexpr (input_field_t::is_scalar)
                                {
                                    return field[CellRef{index}];
                                }
                                else
                                {
                                    return field[CellRef{index}][c];
                                }
                            },
                            [&](std::size_t f, std::size_t s, [[maybe_unused]] std::size_t c, field_value_type value)
                            {
                                if constexpr (input_field_t::is_scalar)
                                {
                                    fine_stencils[f][s] = value;
                                }
                                else
                                {
                                    fine_stencils[f][s](static_cast<size_type>(c)) = value;
                                }
                            });
                    }
                }
                if (!predicted)
                {
                    copy_stencil_values(field, comput_stencil_it.cells(), stencil_values);
                }

                if constexpr (enable_finer_level_flux)
                {
                    // The fine fluxes of an interface all go to the same two cells: sum them first. With copied values, or with
                    // delta_l = 0, each fine flux reads the stencil.
                    detail::evaluate_and_sum_fine_fluxes(
                        flux_params.n_fine_fluxes,
                        flux_sum,
                        fine_flux,
                        FineFluxOf<FluxFunction>{flux_function, data, predicted ? fine_stencils.data() : nullptr, stencil_values},
                        add_fine_flux);
                }
                else
                {
                    flux_function(flux_sum, data, stencil_values);
                }
                flux_sum[0] *= flux_params.left_factor;
                flux_sum[1] *= flux_params.right_factor;
                apply_contrib(interface_it.cells()[0], flux_sum[0]);
                apply_contrib(interface_it.cells()[1], flux_sum[1]);

                interface_it.move_next();
                comput_stencil_it.move_next();
            }
        }

        template <bool enable_finer_level_flux, bool direction, class InterfaceIterator, class StencilIterator, class FluxFunction, class Func>
        void process_boundary_interfaces(InterfaceIterator& interface_it,
                                         StencilIterator& comput_stencil_it,
                                         const FluxFunction& flux_function,
                                         const input_field_t& field,
                                         double factor,
                                         Func&& apply_contrib)
        {
            static_assert(!enable_finer_level_flux);

            FluxValuePair<cfg> flux_values;
            StencilValues<cfg> stencil_values;
            StencilData<cfg> data(comput_stencil_it.cells());

            data.cell_length = data.cells[0].length;

            for (std::size_t ii = 0; ii < comput_stencil_it.interval().size(); ++ii)
            {
                copy_stencil_values(field, data.cells, stencil_values);

                flux_function(flux_values, data, stencil_values);
                if constexpr (direction)
                {
                    flux_values[0] *= factor;
                    apply_contrib(interface_it.cells()[0], flux_values[0]);
                }
                else // opposite direction
                {
                    flux_values[1] *= -factor;
                    apply_contrib(interface_it.cells()[0], flux_values[1]);
                }

                interface_it.move_next();
                comput_stencil_it.move_next();
            }
        }

      public:

        /**
         * This function is used in the Explicit class to iterate over the interior interfaces
         * in a specific direction and receive the contribution computed from the stencil.
         */
        template <Run run_type = Run::Sequential, bool enable_finer_level_flux, class Func>
        void for_each_interior_interface(std::size_t d, input_field_t& field, Func&& apply_contrib)
        {
            const auto flux_function = applied_flux_function(d);
            if (!flux_function)
            {
                return;
            }
            for_each_interior_interface_with<run_type, enable_finer_level_flux>(d, field, flux_function, std::forward<Func>(apply_contrib));
        }

        /**
         * The same with the flux function given, a callable of the signature of FluxDefinition::flux_func instead of the
         * one of the flux definition: a flux kernel can be called here without a std::function.
         */
        template <Run run_type = Run::Sequential, bool enable_finer_level_flux, class FluxFunction, class Func>
        void for_each_interior_interface_with(std::size_t d, input_field_t& field, const FluxFunction& flux_function, Func&& apply_contrib)
        {
            auto& mesh = field.mesh();

            const auto levels = detail::flux_levels(mesh);

            auto& flux_def = flux_definition()[d];

            FluxParameters<enable_finer_level_flux> flux_params;
            flux_params.max_level        = mesh.max_level();
            flux_params.flux_direction   = d;
            flux_params.finer_level_flux = m_finer_level_flux;
            if constexpr (enable_finer_level_flux && !copies_coarse_values)
            {
                flux_params.predictions = detail::finer_level_items<prediction_t>(d, detail::finer_level_max_delta(mesh, m_finer_level_flux));
            }

            // Same level
            for (std::size_t level = levels.min_level; level <= levels.max_level; ++level)
            {
                auto h = mesh.cell_length(level);
                auto h_face = mesh.cell_length(detail::get_dest_level<enable_finer_level_flux>(level, m_finer_level_flux, mesh.max_level()));
                auto factor = h_factor(h_face, h);

                flux_params.set_level(level);
                flux_params.left_factor  = factor;
                flux_params.right_factor = factor;
                flux_params.cell_length  = h_face;

                for_each_interior_interface__same_level<run_type, Get::Intervals>(mesh,
                                                                                  level,
                                                                                  flux_def.direction,
                                                                                  flux_def.stencil,
                                                                                  [&](auto& interface_it, auto& comput_stencil_it)
                                                                                  {
                                                                                      process_interior_interfaces<enable_finer_level_flux>(
                                                                                          flux_params,
                                                                                          interface_it,
                                                                                          comput_stencil_it,
                                                                                          flux_function,
                                                                                          field,
                                                                                          std::forward<Func>(apply_contrib));
                                                                                  });
            }

            // Level jumps (level -- level+1)
            for (std::size_t level = levels.min_level; level < levels.jump_max_level; ++level)
            {
                auto h_l   = mesh.cell_length(level);
                auto h_lp1 = mesh.cell_length(level + 1);

                auto h_face = mesh.cell_length(
                    detail::get_dest_level<enable_finer_level_flux>(level + 1, m_finer_level_flux, mesh.max_level()));

                flux_params.set_level(level + 1);
                flux_params.cell_length = h_face;

                //         |__|   l+1
                //    |____|      l
                //    --------->
                //    direction
                {
                    flux_params.left_factor  = h_factor(h_face, h_l);
                    flux_params.right_factor = h_factor(h_face, h_lp1);

                    for_each_interior_interface__level_jump_direction<run_type, Get::Intervals>(
                        mesh,
                        level,
                        flux_def.direction,
                        flux_def.stencil,
                        [&](auto& interface_it, auto& comput_stencil_it)
                        {
                            process_interior_interfaces<enable_finer_level_flux>(flux_params,
                                                                                 interface_it,
                                                                                 comput_stencil_it,
                                                                                 flux_function,
                                                                                 field,
                                                                                 std::forward<Func>(apply_contrib));
                        });
                }
                //    |__|        l+1
                //       |____|   l
                //    --------->
                //    direction
                {
                    flux_params.left_factor  = h_factor(h_face, h_lp1);
                    flux_params.right_factor = h_factor(h_face, h_l);

                    for_each_interior_interface__level_jump_opposite_direction<run_type, Get::Intervals>(
                        mesh,
                        level,
                        flux_def.direction,
                        flux_def.stencil,
                        [&](auto& interface_it, auto& comput_stencil_it)
                        {
                            process_interior_interfaces<enable_finer_level_flux>(flux_params,
                                                                                 interface_it,
                                                                                 comput_stencil_it,
                                                                                 flux_function,
                                                                                 field,
                                                                                 std::forward<Func>(apply_contrib));
                        });
                }
            }
        }

        /**
         * This function is used in the Explicit class to iterate over the boundary interfaces
         * in a specific direction and receive the contribution computed from the stencil.
         */
        template <Run run_type = Run::Sequential, bool enable_finer_level_flux, class Func>
        void for_each_boundary_interface(std::size_t d, input_field_t& field, Func&& apply_contrib)
        {
            const auto flux_function = applied_flux_function(d);
            if (!flux_function)
            {
                return;
            }
            for_each_boundary_interface_with<run_type, enable_finer_level_flux>(d, field, flux_function, std::forward<Func>(apply_contrib));
        }

        /**
         * The same with the flux function given, see for_each_interior_interface_with().
         */
        template <Run run_type = Run::Sequential, bool enable_finer_level_flux, class FluxFunction, class Func>
        void for_each_boundary_interface_with(std::size_t d, input_field_t& field, const FluxFunction& flux_function, Func&& apply_contrib)
        {
            auto& mesh = field.mesh();

            if (mesh.periodicity()[d])
            {
                return; // no boundary in this direction
            }

            auto& flux_def = flux_definition()[d];

            for_each_level(mesh,
                           [&](auto level)
                           {
                               auto h      = mesh.cell_length(level);
                               auto factor = h_factor(h, h);

                               // Boundary in direction
                               for_each_boundary_interface__direction<run_type, Get::Intervals>(
                                   mesh,
                                   level,
                                   flux_def.direction,
                                   flux_def.stencil,
                                   [&](auto& interface_it, auto& comput_stencil_it)
                                   {
                                       static constexpr bool direction = true;
                                       process_boundary_interfaces<false, direction>(interface_it,
                                                                                     comput_stencil_it,
                                                                                     flux_function,
                                                                                     field,
                                                                                     factor,
                                                                                     std::forward<Func>(apply_contrib));
                                   });

                               // Boundary in opposite direction
                               for_each_boundary_interface__opposite_direction<run_type, Get::Intervals>(
                                   mesh,
                                   level,
                                   flux_def.direction,
                                   flux_def.stencil,
                                   [&](auto& interface_it, auto& comput_stencil_it)
                                   {
                                       static constexpr bool direction = false; // opposite direction
                                       process_boundary_interfaces<false, direction>(interface_it,
                                                                                     comput_stencil_it,
                                                                                     flux_function,
                                                                                     field,
                                                                                     -factor,
                                                                                     std::forward<Func>(apply_contrib));
                                   });
                           });
        }

        /**
         * This function is used in the Assembly class to iterate over the interior interfaces
         * and receive the Jacobian coefficients.
         */
        template <Run run_type = Run::Sequential, Get get_type = Get::Cells, bool include_periodic = true, class Func>
        void for_each_interior_interface_and_coeffs(input_field_t& field, Func&& apply_contrib) const
        {
            auto& mesh = field.mesh();

            auto min_level = mesh[mesh_id_t::cells].min_level();
            auto max_level = mesh[mesh_id_t::cells].max_level();

            for (std::size_t d = 0; d < dim; ++d)
            {
                auto& flux_def = flux_definition()[d];

                auto jacobian_function = flux_def.jacobian_function ? flux_def.jacobian_function
                                                                    : flux_def.jacobian_function_as_conservative();

                if (!jacobian_function)
                {
                    throw std::runtime_error(fmt::format("The jacobian function of operator '{}' has not been implemented.\n"
                                                         "Use option -snes_mf or -snes_fd for an automatic computation of the jacobian matrix.",
                                                         this->name()));
                }

                // Worker variables
                StencilValues<cfg> stencil_values;
                StencilJacobianPair<cfg> jacobians;

                this->template for_each_interior_interface_group<run_type, Get::Intervals, include_periodic>(
                    d,
                    mesh,
                    min_level,
                    max_level,
                    [&](double h_face, double left_factor, double right_factor, auto&& for_each_interface)
                    {
                        for_each_interface(
                            [&](auto& interface_it, auto& comput_stencil_it)
                            {
                                StencilData<cfg> data(comput_stencil_it.cells());
                                data.cell_length = h_face;

                                for (std::size_t ii = 0; ii < comput_stencil_it.interval().size(); ++ii)
                                {
                                    copy_stencil_values(field, comput_stencil_it.cells(), stencil_values);

                                    jacobian_function(jacobians, data, stencil_values);
                                    jacobians[0] *= left_factor;
                                    jacobians[1] *= right_factor;
                                    apply_contrib(interface_it.cells(), comput_stencil_it.cells(), jacobians[0], jacobians[1]);

                                    interface_it.move_next();
                                    comput_stencil_it.move_next();
                                }
                            });
                    });
            }
        }

        /**
         * This function is used in the Assembly class to iterate over the boundary interfaces
         * and receive the Jacobian coefficients.
         */
        template <Run run_type = Run::Sequential, class Func>
        void for_each_boundary_interface_and_coeffs(input_field_t& field, Func&& apply_contrib) const
        {
            auto& mesh = field.mesh();
            for (std::size_t d = 0; d < dim; ++d)
            {
                if (mesh.periodicity()[d])
                {
                    continue; // no boundary in this direction
                }

                auto& flux_def = flux_definition()[d];

                auto jacobian_function = flux_def.jacobian_function ? flux_def.jacobian_function
                                                                    : flux_def.jacobian_function_as_conservative();

                // Worker variables
                StencilValues<cfg> stencil_values;
                StencilJacobianPair<cfg> jacobians;

                for_each_level(mesh,
                               [&](auto level)
                               {
                                   auto h      = mesh.cell_length(level);
                                   auto factor = h_factor(h, h);

                                   // Boundary in direction
                                   for_each_boundary_interface__direction<run_type, Get::Intervals>(
                                       mesh,
                                       level,
                                       flux_def.direction,
                                       flux_def.stencil,
                                       [&](auto& interface_it, auto& comput_stencil_it)
                                       {
                                           StencilData<cfg> data(comput_stencil_it.cells());
                                           data.cell_length = h;

                                           for (std::size_t ii = 0; ii < comput_stencil_it.interval().size(); ++ii)
                                           {
                                               copy_stencil_values(field, comput_stencil_it.cells(), stencil_values);

                                               jacobian_function(jacobians, data, stencil_values);
                                               jacobians[0] *= factor;
                                               apply_contrib(interface_it.cells()[0], comput_stencil_it.cells(), jacobians[0]);

                                               interface_it.move_next();
                                               comput_stencil_it.move_next();
                                           }
                                       });

                                   // Boundary in opposite direction
                                   for_each_boundary_interface__opposite_direction<run_type, Get::Intervals>(
                                       mesh,
                                       level,
                                       flux_def.direction,
                                       flux_def.stencil,
                                       [&](auto& interface_it, auto& comput_stencil_it)
                                       {
                                           StencilData<cfg> data(comput_stencil_it.cells());
                                           data.cell_length = h;

                                           for (std::size_t ii = 0; ii < comput_stencil_it.interval().size(); ++ii)
                                           {
                                               copy_stencil_values(field, comput_stencil_it.cells(), stencil_values);

                                               jacobian_function(jacobians, data, stencil_values);
                                               jacobians[1] *= factor;
                                               apply_contrib(interface_it.cells()[0], comput_stencil_it.cells(), jacobians[1]);

                                               interface_it.move_next();
                                               comput_stencil_it.move_next();
                                           }
                                       });
                               });
            }
        }
    };

} // end namespace samurai
