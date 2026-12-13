// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../samurai_config.hpp"
#include "finer_level_prediction.hpp"
#include "flux_rows.hpp"

// Flux kernels: the flux through one interface, as a functor whose type the compiler knows, and the
// loop over the rows of a flux table that calls it.
//
// A flux kernel of a scheme of dimension `dim` whose input field has `n_comp` components of type `T`, whose stencil
// has `S` cells and whose flux has `output_n_comp` components is a type callable as
//
//     kernel(direction, values, h, flux)
//
// - direction: the direction d of the interface (the flux is the one in the positive direction d), as a
//   flux_direction<d>, which converts to std::size_t. The kernel takes it as a std::size_t, or as a
//   flux_direction<d> whose d is a template parameter to have a formula specialised for each direction:
//
//       void operator()(std::size_t d, const std::array<const T*, S>& values, double h, T* flux) const;
//       template <std::size_t d>
//       void operator()(samurai::flux_direction<d>, const std::array<const T*, S>& values, double h, T* flux) const;
//
// - values: for each stencil cell, in the order of the stencil, a pointer to its n_comp components;
// - h: the length of the cells the flux is computed on;
// - flux: the output_n_comp components of the flux. The kernel assigns all of them.
//
// The scheme turns the direction it evaluates into a flux_direction once, before the loop over its interfaces,
// on every path: on the table loop (run_flux_rows) and on the legacy traversal (the explicit application of
// FluxKernelScheme). A kernel is always called with a direction known at compile time. The one exception is the
// table loop of the erased kernel of flux_kernel_algebra.hpp: its std::function cannot be a template, so it takes the
// direction as a value and turns it into a flux_direction once per table, behind the indirect call.
//
// A kernel may also have
//
//     void prepare(std::size_t d, const T* input, std::size_t n_cells, T* buffer) const;
//
// (or with a flux_direction<d>, as above) which the scheme calls once per direction, before the loop over the
// interfaces. It writes in `buffer`, for each of the `n_cells` stored cells of `input` (n_comp components each), the
// values the kernel reads instead: for instance the primitive variables of the conserved variables. The buffer has the
// size of the input and belongs to the scheme; `values` then points into it. The result for a cell depends on that cell
// only. Without `prepare`, `values` points into the input. When the fluxes are not computed from the tables (see
// FluxKernelScheme), each stencil cell is prepared on its own just before the call, after the prediction of the values at
// finer levels if there is one: the prepared values are then those of the predicted values.
//
// A kernel has prepare() in every direction or in none: a kernel whose prepare() is callable in some directions only is
// not a flux kernel, so that it is rejected at compile time instead of silently left unprepared.
//
// The kernel is called from the table loop, which is a template on its type: the body is inlined.
namespace samurai
{
    /**
     * The direction of the interfaces a flux kernel is called for, known at compile time. It converts to std::size_t.
     */
    template <std::size_t d>
    using flux_direction = std::integral_constant<std::size_t, d>;

    namespace detail
    {
        template <class Kernel, class T, std::size_t S, std::size_t... d>
        constexpr bool is_flux_kernel(std::index_sequence<d...>)
        {
            return (std::is_invocable_v<const Kernel&, flux_direction<d>, const std::array<const T*, S>&, double, T*> && ...);
        }

        // Whether the kernel has a prepare() for the direction d.
        template <class Kernel, class T, std::size_t d>
        concept prepares_in_direction = requires(const Kernel& kernel, const T* input, std::size_t n_cells, T* buffer) {
            kernel.prepare(flux_direction<d>{}, input, n_cells, buffer);
        };

        // The number of directions d < dim where the kernel has a prepare().
        template <class Kernel, class T, std::size_t... d>
        constexpr std::size_t count_prepared_directions(std::index_sequence<d...>)
        {
            return (std::size_t{prepares_in_direction<Kernel, T, d>} + ... + 0);
        }

        template <class Kernel, class T, std::size_t dim>
        inline constexpr std::size_t prepared_directions = count_prepared_directions<Kernel, T>(std::make_index_sequence<dim>{});

        /**
         * Calls `f(flux_direction<d>{})` for the direction d < dim, known at run time.
         */
        template <std::size_t dim, std::size_t first = 0, class Func>
        SAMURAI_ALWAYS_INLINE void with_flux_direction([[maybe_unused]] std::size_t d, Func&& f)
        {
            if constexpr (first + 1 == dim)
            {
                assert(d == first);
                f(flux_direction<first>{});
            }
            else if (d == first)
            {
                f(flux_direction<first>{});
            }
            else
            {
                with_flux_direction<dim, first + 1>(d, std::forward<Func>(f));
            }
        }
    }

    /**
     * A flux kernel of a scheme of dimension dim whose prepare(), if it has one, is callable in every direction.
     */
    template <class Kernel, class T, std::size_t dim>
    concept preparing_flux_kernel = detail::prepared_directions<Kernel, T, dim> == dim;

    /**
     * A flux kernel of a scheme of dimension dim (see the interface description above): callable in each direction, and
     * with a prepare() in every direction or in none.
     */
    template <class Kernel, class T, std::size_t S, std::size_t dim>
    concept flux_kernel = detail::is_flux_kernel<Kernel, T, S>(std::make_index_sequence<dim>{})
                       && (detail::prepared_directions<Kernel, T, dim> == 0 || preparing_flux_kernel<Kernel, T, dim>);

    namespace detail
    {
        // Adds the flux, scaled by `factor`, to the components of a cell (side 0 of an interface), or subtracts it (side 1).
        template <std::size_t side, std::size_t output_n_comp, class T>
        SAMURAI_ALWAYS_INLINE void add_flux_contribution(T* cell, double factor, const std::array<T, output_n_comp>& flux)
        {
            for (std::size_t c = 0; c < output_n_comp; ++c)
            {
                if constexpr (side == 0)
                {
                    cell[c] += factor * flux[c];
                }
                else
                {
                    cell[c] -= factor * flux[c];
                }
            }
        }

        // Moves the pointers to the stencil cells to the next interface of a row.
        template <std::size_t n_comp, class T, std::size_t S>
        SAMURAI_ALWAYS_INLINE void next_interface(std::array<const T*, S>& values)
        {
            for (auto& v : values)
            {
                v += n_comp; // cppcheck-suppress useStlAlgorithm
            }
        }

        // Adds the flux of each interface of a row to the cell on its side 0 and subtracts it from the cell on its side 1, each
        // scaled by its factor. `flux_of(flux)` computes the flux of the next interface of the row.
        template <std::size_t output_n_comp, class T, std::size_t R, class FluxOf>
        SAMURAI_ALWAYS_INLINE void add_row_fluxes(const FluxRow<R>& flux_row, T* output, FluxOf&& flux_of)
        {
            std::array<T, output_n_comp> flux;
            // Whether a side receives a flux, and where: tested once per row, not once per interface.
            const bool receives0 = flux_row.receiving_cell[0] != no_flux_cell;
            const bool receives1 = flux_row.receiving_cell[1] != no_flux_cell;
            const double factor0 = flux_row.contribution_factor[0];
            const double factor1 = flux_row.contribution_factor[1];
            const auto n         = flux_row.interface_count;
            if (flux_row.mode[0] == ReceivingCellMode::consecutive && flux_row.mode[1] == ReceivingCellMode::consecutive)
            {
                // Equal levels, the fast path: the receiving cells are consecutive, their pointers just advance.
                T* cell0 = receives0 ? output + flux_row.receiving_cell[0] * output_n_comp : nullptr;
                T* cell1 = receives1 ? output + flux_row.receiving_cell[1] * output_n_comp : nullptr;
                for (std::size_t ii = 0; ii < n; ++ii)
                {
                    flux_of(flux);
                    if (receives0)
                    {
                        add_flux_contribution<0>(cell0, factor0, flux);
                        cell0 += output_n_comp;
                    }
                    if (receives1)
                    {
                        add_flux_contribution<1>(cell1, factor1, flux);
                        cell1 += output_n_comp;
                    }
                }
            }
            else
            {
                // A level jump: the receiving cell of a side moves by flux_row_step().
                for (std::size_t ii = 0; ii < n; ++ii)
                {
                    flux_of(flux);
                    if (receives0)
                    {
                        add_flux_contribution<0>(output + (flux_row.receiving_cell[0] + flux_row_step(flux_row.mode[0], ii)) * output_n_comp,
                                                 factor0,
                                                 flux);
                    }
                    if (receives1)
                    {
                        add_flux_contribution<1>(output + (flux_row.receiving_cell[1] + flux_row_step(flux_row.mode[1], ii)) * output_n_comp,
                                                 factor1,
                                                 flux);
                    }
                }
            }
        }

        // Calls a kernel on the raw values of the stencil cells: a kernel that prepares its values gets each one prepared
        // first. For the paths that do not run the table loop.
        template <std::size_t dim, std::size_t S, std::size_t n_comp, class T, class Kernel, std::size_t d>
        void call_flux_kernel(const Kernel& kernel, flux_direction<d> direction, const std::array<const T*, S>& raw, double h, T* flux)
        {
            if constexpr (preparing_flux_kernel<Kernel, T, dim>)
            {
                std::array<std::array<T, n_comp>, S> prepared;
                std::array<const T*, S> values;
                for (std::size_t s = 0; s < S; ++s)
                {
                    kernel.prepare(direction, raw[s], 1, prepared[s].data());
                    values[s] = prepared[s].data();
                }
                kernel(direction, values, h, flux);
            }
            else
            {
                kernel(direction, raw, h, flux);
            }
        }

        // Adds a fine flux to the sum of the fine fluxes of an interface (see evaluate_and_sum_fine_fluxes()).
        struct AddFineFlux
        {
            template <class T, std::size_t output_n_comp>
            SAMURAI_ALWAYS_INLINE void operator()(std::array<T, output_n_comp>& sum, const std::array<T, output_n_comp>& fine_flux) const
            {
                for (std::size_t c = 0; c < output_n_comp; ++c)
                {
                    sum[c] += fine_flux[c];
                }
            }
        };

        // How a table loop calls the kernel on the values of a stencil, for the flux of an interface:
        // - KernelCall: directly, on the values it reads, the input or what its prepare() wrote (the plain table loop);
        // - PreparingKernelCall: on raw values, each prepared on its own first (see call_flux_kernel());
        // - CopiedFineFluxesCall: the same, n_fine_fluxes times on the same values, the fine fluxes summed in their order: the
        //   fluxes at finer levels with copied values (see finer_level_values_copied).
        struct KernelCall
        {
            template <class Kernel, std::size_t d, class T, std::size_t S, class Flux>
            SAMURAI_ALWAYS_INLINE void
            operator()(const Kernel& kernel, flux_direction<d> direction, const std::array<const T*, S>& values, double h, Flux& flux) const
            {
                kernel(direction, values, h, flux.data());
            }
        };

        template <std::size_t dim, std::size_t n_comp>
        struct PreparingKernelCall
        {
            template <class Kernel, std::size_t d, class T, std::size_t S, class Flux>
            SAMURAI_ALWAYS_INLINE void
            operator()(const Kernel& kernel, flux_direction<d> direction, const std::array<const T*, S>& values, double h, Flux& flux) const
            {
                call_flux_kernel<dim, S, n_comp>(kernel, direction, values, h, flux.data());
            }
        };

        template <std::size_t dim, std::size_t n_comp>
        struct CopiedFineFluxesCall
        {
            std::size_t n_fine_fluxes;

            template <class Kernel, std::size_t d, class T, std::size_t S, class Flux>
            SAMURAI_ALWAYS_INLINE void
            operator()(const Kernel& kernel, flux_direction<d> direction, const std::array<const T*, S>& values, double h, Flux& flux) const
            {
                Flux fine_flux;
                evaluate_and_sum_fine_fluxes(
                    n_fine_fluxes,
                    flux,
                    fine_flux,
                    [&](std::size_t, Flux& fine)
                    {
                        call_flux_kernel<dim, S, n_comp>(kernel, direction, values, h, fine.data());
                    },
                    AddFineFlux{});
            }
        };

        // The flux of the next interface of a row of stencil cells: `values` point to the cells of the stencil of that
        // interface, then move on to the next one; `call` says how the kernel is called on them. A function object rather
        // than a lambda: its call is always inlined into the loop of add_row_fluxes(), with `values` kept by value, where gcc
        // leaves a lambda as a call and the flux loop up to 1.5 times slower.
        template <std::size_t n_comp, class T, std::size_t S, class Kernel, std::size_t d, class Call = KernelCall>
        struct StencilFluxOf
        {
            const Kernel& kernel;
            flux_direction<d> direction;
            std::array<const T*, S> values;
            double h;
            [[no_unique_address]] Call call{};

            // The stencil cells of the first interface of `flux_row`, in `data`
            StencilFluxOf(const Kernel& kernel_, flux_direction<d> direction_, const FluxRow<S>& flux_row, const T* data, Call call_ = {})
                : kernel(kernel_)
                , direction(direction_)
                , h(flux_row.cell_length)
                , call(call_)
            {
                for (std::size_t s = 0; s < S; ++s)
                {
                    values[s] = data + flux_row.stencil[s] * n_comp;
                }
            }

            template <class Flux>
            SAMURAI_ALWAYS_INLINE void operator()(Flux& flux)
            {
                call(kernel, direction, values, h, flux);
                next_interface<n_comp>(values);
            }
        };

        // The loop over the interfaces of the rows of a table. `prepared` is what the kernel reads: the input data, or what its
        // prepare() wrote.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel, std::size_t d>
        void
        apply_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> flux_rows, flux_direction<d> direction, const T* prepared, T* output)
        {
            for (const auto& flux_row : flux_rows)
            {
                StencilFluxOf<n_comp, T, S, Kernel, d> flux_of(kernel, direction, flux_row, prepared);
                add_row_fluxes<output_n_comp>(flux_row, output, flux_of);
            }
        }

        // Turns the direction into a flux_direction, prepares the input if the kernel asks for it, then runs the loop.
        // `n_cells` is the number of stored cells of the input.
        template <std::size_t dim, std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void
        run_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> flux_rows, std::size_t d, const T* input, std::size_t n_cells, T* output)
        {
            with_flux_direction<dim>(d,
                                     [&](auto direction)
                                     {
                                         // Uninitialised: prepare() writes every value.
                                         std::unique_ptr<T[]> buffer;
                                         const T* prepared = input;
                                         if constexpr (preparing_flux_kernel<Kernel, T, dim>)
                                         {
                                             buffer = std::make_unique_for_overwrite<T[]>(n_cells * n_comp);
                                             kernel.prepare(direction, input, n_cells, buffer.get());
                                             prepared = buffer.get();
                                         }
                                         apply_flux_rows<S, n_comp, output_n_comp>(kernel, flux_rows, direction, prepared, output);
                                     });
        }
    }

    namespace detail
    {
        // The flux of the next interface of a row whose fine stencil values are predicted (see FinerFluxRow): the prediction
        // of its fine stencils from the rows of its box, then its fine fluxes, summed. The kernel reads the raw predicted
        // values: a kernel that prepares its values gets each one prepared on its own (see call_flux_kernel()). Its call is
        // inlined into the loop of add_row_fluxes(), as the one of StencilFluxOf: left as a call, gcc inlines the rest
        // otherwise, and the rows of a std::function flux are up to 15 % slower.
        template <std::size_t dim, std::size_t n_comp, class T, std::size_t S, class Kernel, std::size_t d, class Prediction>
        struct PredictedFineFluxesOf
        {
            const Kernel& kernel;
            flux_direction<d> direction;
            const Prediction& prediction;
            std::span<const std::size_t> box_rows;
            const T* input;
            double h;
            FineStencilValues<T, S, n_comp>& fine_stencils;
            std::size_t shift = 0; // the interface in the row

            template <class Flux>
            SAMURAI_ALWAYS_INLINE void operator()(Flux& flux)
            {
                prediction.predict_fine_stencils(
                    box_rows,
                    shift,
                    [this](std::size_t index, std::size_t c)
                    {
                        return input[index * n_comp + c];
                    },
                    fine_stencils);
                Flux fine_flux;
                evaluate_and_sum_fine_fluxes(
                    prediction.n_fine_fluxes(),
                    flux,
                    fine_flux,
                    [&](std::size_t f, Flux& fine)
                    {
                        call_flux_kernel<dim, S, n_comp>(kernel, direction, fine_stencils.pointers(f), h, fine.data());
                    },
                    AddFineFlux{});
                ++shift;
            }
        };

        /**
         * The loop over the rows of a table with fluxes at finer levels (see FinerFluxRow). A row of delta_l = 0 calls the kernel
         * on its stencil cells. A row of delta_l > 0 computes the stencil values of the fine fluxes of each interface, predicted
         * from its box with predictions[delta_l] (see PredictedFineFluxesOf) or copied from its stencil (see
         * finer_level_values_copied), calls the kernel on each of them and adds the fine fluxes, in their order, before the
         * contributions. The kernel reads the raw input: a kernel that prepares its values gets each value prepared on its own
         * (see call_flux_kernel()), as on the traversal of the interfaces. `predictions` is empty when the values are copied: the
         * type of its elements gives the prediction stencil radius, and so whether they are.
         */
        template <std::size_t dim, std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel, class Prediction, std::size_t d>
        void apply_finer_flux_rows(const Kernel& kernel,
                                   std::span<const FinerFluxRow<S>> flux_rows,
                                   std::span<const std::size_t> pool,
                                   const std::vector<Prediction>& predictions,
                                   flux_direction<d> direction,
                                   const T* input,
                                   T* output)
        {
            static constexpr bool copied = finer_level_values_copied<S, Prediction::prediction_stencil_radius>;
            thread_local FineStencilValues<T, S, n_comp> fine_stencils; // unused when the values are copied

            for (const auto& [flux_row, box_rows, delta_l] : flux_rows)
            {
                if (delta_l == 0)
                {
                    StencilFluxOf<n_comp, T, S, Kernel, d, PreparingKernelCall<dim, n_comp>> flux_of(kernel, direction, flux_row, input);
                    add_row_fluxes<output_n_comp>(flux_row, output, flux_of);
                }
                else if constexpr (copied)
                {
                    // Every fine flux of an interface reads its stencil.
                    assert(box_rows.count == 0);
                    const CopiedFineFluxesCall<dim, n_comp> copies{std::size_t{1} << ((dim - 1) * delta_l)};
                    StencilFluxOf<n_comp, T, S, Kernel, d, CopiedFineFluxesCall<dim, n_comp>> flux_of(kernel, direction, flux_row, input, copies);
                    add_row_fluxes<output_n_comp>(flux_row, output, flux_of);
                }
                else
                {
                    assert(delta_l < predictions.size() && box_rows.count == predictions[delta_l].box_rows());
                    PredictedFineFluxesOf<dim, n_comp, T, S, Kernel, d, Prediction> flux_of{kernel,
                                                                                            direction,
                                                                                            predictions[delta_l],
                                                                                            cells_of(pool, box_rows),
                                                                                            input,
                                                                                            flux_row.cell_length,
                                                                                            fine_stencils};
                    add_row_fluxes<output_n_comp>(flux_row, output, flux_of);
                }
            }
        }

        // Turns the direction into a flux_direction, then runs the loop over the rows of a table with fluxes at finer levels.
        template <std::size_t dim, std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel, class Prediction>
        void run_finer_flux_rows(const Kernel& kernel,
                                 std::span<const FinerFluxRow<S>> flux_rows,
                                 std::span<const std::size_t> pool,
                                 const std::vector<Prediction>& predictions,
                                 std::size_t d,
                                 const T* input,
                                 T* output)
        {
            with_flux_direction<dim>(
                d,
                [&](auto direction)
                {
                    apply_finer_flux_rows<dim, S, n_comp, output_n_comp>(kernel, flux_rows, pool, predictions, direction, input, output);
                });
        }
    }

    namespace detail
    {
        // A kernel that runs the whole loop over the rows of a table itself: an erased kernel.
        template <class Kernel, std::size_t S, class T>
        concept table_running_flux_kernel = requires(const Kernel& kernel,
                                                     std::span<const FluxRow<S>> flux_rows,
                                                     std::size_t d,
                                                     const T* input,
                                                     std::size_t n_cells,
                                                     T* output) { kernel.run(flux_rows, d, input, n_cells, output); };

        // The table loop of any kernel: through its own type, or the indirect call of a kernel that runs it itself.
        template <std::size_t dim, std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void dispatch_flux_rows(const Kernel& kernel,
                                std::span<const FluxRow<S>> flux_rows,
                                std::size_t d,
                                const T* input,
                                std::size_t n_cells,
                                T* output)
        {
            if constexpr (table_running_flux_kernel<Kernel, S, T>)
            {
                kernel.run(flux_rows, d, input, n_cells, output);
            }
            else
            {
                run_flux_rows<dim, S, n_comp, output_n_comp>(kernel, flux_rows, d, input, n_cells, output);
            }
        }
    }
}
