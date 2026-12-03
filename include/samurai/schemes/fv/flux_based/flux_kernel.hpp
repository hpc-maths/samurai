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

#include "../../../thread_blocks.hpp"
#include "flux_bands.hpp"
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
// which the scheme calls once per direction, before the loop over the interfaces, on all the stored cells. It writes
// in `buffer`, for each of the `n_cells` stored cells of `input` (n_comp components each), the values the kernel reads
// instead: for instance the primitive variables of the conserved variables. The buffer has the size of the
// input and belongs to the scheme; `values` then points into it. Without `prepare`, `values` points into the input. When the fluxes are not
// computed from the tables (see FluxKernelScheme), each stencil cell is prepared on its own just before the call, after the prediction of
// the values at finer levels if there is one: the prepared values are then those of the predicted values.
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
// Two optional flags let the table loop use the OpenMP threads, with the same result to the last bit:
//
//     static constexpr bool thread_safe      = true; // operator() (and prepare()) may be called by several threads at once
//     static constexpr bool cellwise_prepare = true; // prepare() of a cell depends on that cell only, on any part of the cells
//
// Without thread_safe, the kernel is called by one thread. Without cellwise_prepare, prepare() is called once on all the
// cells. The kernels of the algebra are thread_safe when the kernels they combine are.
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

    // A kernel that may be called by several threads at once, which the loop over a table then does when the threads are
    // available (see flux_bands.hpp): it says so with `static constexpr bool thread_safe = true;`. A kernel that does not
    // is called by one thread at a time, as is its prepare().
    template <class Kernel>
    concept thread_safe_flux_kernel = requires { requires Kernel::thread_safe; };

    // A preparing kernel whose prepare() gives for a cell a result that depends on that cell only, and that may be called
    // on any part of the cells: it says so with `static constexpr bool cellwise_prepare = true;`. A thread_safe kernel that
    // does is then prepared on blocks of cells by several threads. Otherwise prepare() is called once per direction, on all
    // the cells.
    template <class Kernel>
    concept cellwise_preparing_flux_kernel = requires { requires Kernel::cellwise_prepare; };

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
        // The flux through the interfaces [first, last) of a row, added to the receiving cell on side 0 and subtracted from
        // the one on side 1, each scaled by its factor, for the receiving cells whose storage index `keep` accepts: the one
        // implementation of the conservative flux semantics, for the sequential loop (which keeps every cell) and for the
        // loop by bands (which keeps the cells of its band). `prepared` is what the kernel reads: the input data, or what
        // its prepare() wrote.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel, class Keep>
        SAMURAI_INLINE void accumulate_flux_segment(const Kernel& kernel,
                                                    const FluxRow<S>& row,
                                                    std::size_t first,
                                                    std::size_t last,
                                                    std::size_t d,
                                                    const T* prepared,
                                                    T* output,
                                                    Keep&& keep)
        {
            std::array<T, output_n_comp> flux;
            std::array<const T*, S> values;
            for (std::size_t s = 0; s < S; ++s)
            {
                values[s] = prepared + (row.stencil[s] + first) * n_comp;
            }
            // Whether a side receives a flux: tested once per row, not once per interface.
            const bool receives0 = row.cell[0] != no_flux_cell;
            const bool receives1 = row.cell[1] != no_flux_cell;
            for (std::size_t ii = first; ii < last; ++ii)
            {
                kernel(d, values, row.h, flux.data());
                if (receives0)
                {
                    const std::size_t index = row.cell[0] + flux_row_step(row.mode[0], ii);
                    if (keep(index))
                    {
                        T* cell = output + index * output_n_comp;
                        for (std::size_t c = 0; c < output_n_comp; ++c)
                        {
                            cell[c] += row.factor[0] * flux[c];
                        }
                    }
                }
                if (receives1)
                {
                    const std::size_t index = row.cell[1] + flux_row_step(row.mode[1], ii);
                    if (keep(index))
                    {
                        T* cell = output + index * output_n_comp;
                        for (std::size_t c = 0; c < output_n_comp; ++c)
                        {
                            cell[c] -= row.factor[1] * flux[c];
                        }
                    }
                }
                for (auto& v : values)
                {
                    v += n_comp; // cppcheck-suppress useStlAlgorithm
                }
            }
        }

        // The loop over the interfaces of the rows of a table, in the order of the table.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void apply_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> flux_rows, std::size_t d, const T* prepared, T* output)
        {
            for (const auto& flux_row : flux_rows)
            {
                accumulate_flux_segment<S, n_comp, output_n_comp>(kernel,
                                                                  flux_row,
                                                                  0,
                                                                  flux_row.len,
                                                                  d,
                                                                  prepared,
                                                                  output,
                                                                  [](std::size_t)
                                                                  {
                                                                      return true;
                                                                  });
            }
        }

        // The same loop run by several threads, each on a band of the cells (see flux_bands.hpp): the result is the
        // one of apply_flux_rows to the last bit. `n_cells` is the number of stored cells.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void apply_flux_rows_by_band(const Kernel& kernel,
                                     std::span<const FluxRow<S>> flux_rows,
                                     std::size_t d,
                                     const T* prepared,
                                     std::size_t n_cells,
                                     T* output)
        {
            for_each_flux_segment_by_band<S>(flux_rows,
                                             n_cells,
                                             [&](const FluxSegment& segment, std::size_t cell_lo, std::size_t cell_hi)
                                             {
                                                 accumulate_flux_segment<S, n_comp, output_n_comp>(kernel,
                                                                                                   flux_rows[segment.row],
                                                                                                   segment.first,
                                                                                                   segment.last,
                                                                                                   d,
                                                                                                   prepared,
                                                                                                   output,
                                                                                                   [&](std::size_t index)
                                                                                                   {
                                                                                                       return index >= cell_lo
                                                                                                           && index < cell_hi;
                                                                                                   });
                                             });
        }

        // Prepares the input if the kernel asks for it, binds the direction if the kernel can, then runs the loop. `n_cells` is the
        // number of stored cells of the input. The loop is run by several threads, by bands of cells, when the kernel is
        // thread_safe and the mesh large enough; prepare() is then called on blocks of cells by several threads when the
        // kernel also says cellwise_prepare, and once on all the cells otherwise.
        template <std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T, class Kernel>
        void
        run_flux_rows(const Kernel& kernel, std::span<const FluxRow<S>> flux_rows, std::size_t d, const T* input, std::size_t n_cells, T* output)
        {
            const bool parallel = thread_safe_flux_kernel<Kernel> && flux_rows_in_parallel(n_cells);

            // Uninitialised: prepare() writes every value.
            std::unique_ptr<T[]> buffer;
            const T* prepared = input;
            if constexpr (preparing_flux_kernel<Kernel, T>)
            {
                buffer = std::make_unique_for_overwrite<T[]>(n_cells * n_comp);
                // a named T*: cppcheck loses the element type of buffer.get() through the templates
                T* const buffer_data = buffer.get();
                if constexpr (thread_safe_flux_kernel<Kernel> && cellwise_preparing_flux_kernel<Kernel>)
                {
                    if (parallel)
                    {
                        for_each_block(n_cells,
                                       [&](std::size_t first, std::size_t last)
                                       {
                                           kernel.prepare(d, input + first * n_comp, last - first, buffer_data + first * n_comp);
                                       });
                    }
                    else
                    {
                        kernel.prepare(d, input, n_cells, buffer_data);
                    }
                }
                else
                {
                    kernel.prepare(d, input, n_cells, buffer_data);
                }
                prepared = buffer_data;
            }
            auto loop = [&](const auto& bound)
            {
                if constexpr (thread_safe_flux_kernel<Kernel>)
                {
                    if (parallel)
                    {
                        apply_flux_rows_by_band<S, n_comp, output_n_comp>(bound, flux_rows, d, prepared, n_cells, output);
                        return;
                    }
                }
                apply_flux_rows<S, n_comp, output_n_comp>(bound, flux_rows, d, prepared, output);
            };
            if constexpr (direction_binding_flux_kernel<Kernel>)
            {
                kernel.bind_direction(d, loop);
            }
            else
            {
                loop(kernel);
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
