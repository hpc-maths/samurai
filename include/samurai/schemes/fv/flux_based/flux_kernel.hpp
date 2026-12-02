// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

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
        // The loop over the interfaces of the rows of a table: the flux of each interface is added to the cell on
        // its side 0 and subtracted from the cell on its side 1, each scaled by its factor. `prepared` is what the
        // kernel reads: the input data, or what its prepare() wrote.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void apply_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> rows, std::size_t d, const T* prepared, T* output)
        {
            std::array<T, output_n_comp> flux;
            std::array<const T*, S> values;
            for (const auto& row : rows)
            {
                for (std::size_t s = 0; s < S; ++s)
                {
                    values[s] = prepared + row.stencil[s] * n_comp;
                }
                for (std::size_t ii = 0; ii < row.len; ++ii)
                {
                    kernel(d, values, row.h, flux.data());
                    if (row.cell[0] != no_flux_cell)
                    {
                        T* cell = output + (row.cell[0] + flux_row_step(row.mode[0], ii)) * output_n_comp;
                        for (std::size_t c = 0; c < output_n_comp; ++c)
                        {
                            cell[c] += row.factor[0] * flux[c];
                        }
                    }
                    if (row.cell[1] != no_flux_cell)
                    {
                        T* cell = output + (row.cell[1] + flux_row_step(row.mode[1], ii)) * output_n_comp;
                        for (std::size_t c = 0; c < output_n_comp; ++c)
                        {
                            cell[c] -= row.factor[1] * flux[c];
                        }
                    }
                    for (auto& v : values)
                    {
                        v += n_comp;
                    }
                }
            }
        }

        // Prepares the input if the kernel asks for it, then runs the loop. `n_cells` is the number of stored cells of the input.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void
        run_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> rows, std::size_t d, const T* input, std::size_t n_cells, T* output)
        {
            if constexpr (preparing_flux_kernel<Kernel, T>)
            {
                std::vector<T> buffer(n_cells * n_comp);
                kernel.prepare(d, input, n_cells, buffer.data());
                apply_flux_rows<S, n_comp, output_n_comp>(kernel, rows, d, static_cast<const T*>(buffer.data()), output);
            }
            else
            {
                apply_flux_rows<S, n_comp, output_n_comp>(kernel, rows, d, input, output);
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
                                                     std::span<const FluxRow<S>> rows,
                                                     std::size_t d,
                                                     const T* input,
                                                     std::size_t n_cells,
                                                     T* output) { kernel.run(rows, d, input, n_cells, output); };

        // The table loop of any kernel: through its own type, or the indirect call of a kernel that runs it itself.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void
        dispatch_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> rows, std::size_t d, const T* input, std::size_t n_cells, T* output)
        {
            if constexpr (table_running_flux_kernel<Kernel, S, T>)
            {
                kernel.run(rows, d, input, n_cells, output);
            }
            else
            {
                run_flux_rows<S, n_comp, output_n_comp>(kernel, rows, d, input, n_cells, output);
            }
        }
    }
}
