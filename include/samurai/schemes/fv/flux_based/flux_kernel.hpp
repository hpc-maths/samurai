// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <concepts>
#include <cstddef>
#include <functional>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include "../../../samurai_config.hpp"
#include "flux_rows.hpp"

// Flux kernels: the flux through one interface, as a functor whose type the compiler knows, and the
// loop over the rows of a flux table that calls it.
//
// A flux kernel of a scheme whose input field has `n_comp` components of type `T`, whose stencil has
// `S` cells and whose flux has `output_n_comp` components is a type with
//
//     void operator()(std::size_t d, const std::array<const T*, S>& values, double h, T* flux) const;
//
// - d: the direction of the interface (the flux is the one in the positive direction d);
// - values: for each stencil cell, in the order of the stencil, a pointer to its n_comp components;
// - h: the length of the cells the flux is computed on;
// - flux: the output_n_comp components of the flux. The kernel assigns all of them.
//
// A kernel may also have
//
//     void prepare(std::size_t d, const T* input, std::size_t n_cells, T* buffer) const;
//
// which the scheme calls once per direction, before the loop over the interfaces. It writes in `buffer`,
// for each of the `n_cells` stored cells of `input` (n_comp components each), the values the kernel reads
// instead: for instance the primitive variables of the conserved variables. The buffer has the size of the
// input and belongs to the scheme; `values` then points into it. The result for a cell depends on that cell only.
// Without `prepare`, `values` points into the input. When the fluxes are not computed from the tables (see
// FluxKernelScheme), each stencil cell is prepared on its own just before the call, after the prediction of the
// values at finer levels if there is one: the prepared values are then those of the predicted values.
//
// A kernel may finally have
//
//     template <class Loop> void bind_direction(std::size_t d, Loop&& loop) const;
//
// which calls `loop(bound)` with a kernel `bound`, of any type satisfying the interface above (it ignores the `d` it is
// given), that is specialised for the direction d: typically a type holding the direction as a template parameter, so that
// its operator() does not branch on it at each interface. A table has one direction, hence one call per table.
// bind_direction must return void, explicitly or through deduction, and call loop(bound). A non-void return type is rejected
// at compile time. The kernels of the algebra (scaled, sum) and the erased kernel do not bind the direction themselves: an erased kernel
// binds the one of the kernel it holds.
//
// The kernel is called from the table loop, which is a template on its type: the body is inlined.
namespace samurai
{
    template <class Kernel, class T, std::size_t S>
    concept flux_kernel = requires(const Kernel& kernel, std::size_t d, const std::array<const T*, S>& values, double h, T* flux) {
        kernel(d, values, h, flux);
    };

    template <class Kernel, class T>
    concept preparing_flux_kernel = requires(const Kernel& kernel, std::size_t d, const T* input, std::size_t n_cells, T* buffer) {
        kernel.prepare(d, input, n_cells, buffer);
    };

    namespace detail
    {
        // A callable that stands for the loop over the interfaces in the probe of direction_binding_flux_kernel.
        struct direction_probe
        {
            template <class BoundKernel>
            void operator()(const BoundKernel&) const
            {
            }
        };
    }

    // A kernel with a bind_direction of any signature the loop could call.
    template <class Kernel>
    concept has_bind_direction = requires(const Kernel& kernel, std::size_t d) { kernel.bind_direction(d, detail::direction_probe{}); };

    // A kernel that can specialise itself for a direction known at run time, so that the loop over the interfaces of a table, which
    // has a single direction, calls a kernel whose direction the compiler knows (see the interface description above).
    // bind_direction must return void: the loop runs inside `loop(bound)` and the scheme ignores the return value, so a
    // bind_direction that returned its bound kernel instead of calling `loop(bound)` would give a silent zero flux. A kernel
    // that has a bind_direction not returning void is rejected at compile time by the schemes (see FluxKernelScheme).
    template <class Kernel>
    concept direction_binding_flux_kernel = has_bind_direction<Kernel> && requires(const Kernel& kernel, std::size_t d) {
        { kernel.bind_direction(d, detail::direction_probe{}) } -> std::same_as<void>;
    };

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

        // The loop over the interfaces of the rows of a table: the flux of each interface is added to the cell on
        // its side 0 and subtracted from the cell on its side 1, each scaled by its factor. `prepared` is what the
        // kernel reads: the input data, or what its prepare() wrote.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void apply_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> flux_rows, std::size_t d, const T* prepared, T* output)
        {
            std::array<T, output_n_comp> flux;
            std::array<const T*, S> values;
            for (const auto& flux_row : flux_rows)
            {
                for (std::size_t s = 0; s < S; ++s)
                {
                    values[s] = prepared + flux_row.stencil[s] * n_comp;
                }
                // Whether a side receives a flux, and where: tested once per row, not once per interface.
                const bool receives0  = flux_row.receiving_cell[0] != no_flux_cell;
                const bool receives1  = flux_row.receiving_cell[1] != no_flux_cell;
                const double factor0  = flux_row.contribution_factor[0];
                const double factor1  = flux_row.contribution_factor[1];
                const auto n          = flux_row.interface_count;
                const double h        = flux_row.cell_length;
                if (flux_row.mode[0] == ReceivingCellMode::consecutive && flux_row.mode[1] == ReceivingCellMode::consecutive)
                {
                    // Equal levels, the fast path: the receiving cells are consecutive, their pointers just advance.
                    T* cell0 = receives0 ? output + flux_row.receiving_cell[0] * output_n_comp : nullptr;
                    T* cell1 = receives1 ? output + flux_row.receiving_cell[1] * output_n_comp : nullptr;
                    for (std::size_t ii = 0; ii < n; ++ii)
                    {
                        kernel(d, values, h, flux.data());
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
                        next_interface<n_comp>(values);
                    }
                }
                else
                {
                    // A level jump: the receiving cell of a side moves by flux_row_step().
                    for (std::size_t ii = 0; ii < n; ++ii)
                    {
                        kernel(d, values, h, flux.data());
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
                        next_interface<n_comp>(values);
                    }
                }
            }
        }

        // Prepares the input if the kernel asks for it, binds the direction if the kernel can, then runs the loop. `n_cells` is the
        // number of stored cells of the input.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void
        run_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> flux_rows, std::size_t d, const T* input, std::size_t n_cells, T* output)
        {
            // Uninitialised: prepare() writes every value.
            std::unique_ptr<T[]> buffer;
            const T* prepared = input;
            if constexpr (preparing_flux_kernel<Kernel, T>)
            {
                buffer = std::make_unique_for_overwrite<T[]>(n_cells * n_comp);
                kernel.prepare(d, input, n_cells, buffer.get());
                prepared = buffer.get();
            }
            if constexpr (direction_binding_flux_kernel<Kernel>)
            {
                kernel.bind_direction(d,
                                      [&](const auto& bound)
                                      {
                                          apply_flux_rows<S, n_comp, output_n_comp>(bound, flux_rows, d, prepared, output);
                                      });
            }
            else
            {
                apply_flux_rows<S, n_comp, output_n_comp>(kernel, flux_rows, d, prepared, output);
            }
        }

        // Calls a kernel on the raw values of the stencil cells: a kernel that prepares its values gets each one prepared
        // first. For the paths that do not run the table loop.
        template <std::size_t S, std::size_t n_comp, class T, class Kernel>
        void call_flux_kernel(const Kernel& kernel, std::size_t d, const std::array<const T*, S>& raw, double h, T* flux)
        {
            if constexpr (preparing_flux_kernel<Kernel, T>)
            {
                std::array<std::array<T, n_comp>, S> prepared;
                std::array<const T*, S> values;
                for (std::size_t s = 0; s < S; ++s)
                {
                    kernel.prepare(d, raw[s], 1, prepared[s].data());
                    values[s] = prepared[s].data();
                }
                kernel(d, values, h, flux);
            }
            else
            {
                kernel(d, raw, h, flux);
            }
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
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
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
                run_flux_rows<S, n_comp, output_n_comp>(kernel, flux_rows, d, input, n_cells, output);
            }
        }
    }
}
