// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <functional>
#include <span>
#include <type_traits>

#include "flux_kernel.hpp"

// The algebra of flux kernels: the types of `scalar * scheme` and `scheme1 + scheme2` for schemes with a flux
// kernel, and the type erasure of a kernel at the grain of a table.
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

        template <class Direction, class T>
            requires preparing_flux_kernel<Kernel, T>
        void prepare(Direction direction, const T* input, std::size_t n_cells, T* buffer) const
        {
            m_kernel.prepare(direction, input, n_cells, buffer);
        }

        const Kernel& kernel() const
        {
            return m_kernel;
        }

        double scalar() const
        {
            return m_scalar;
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

        const First& first() const
        {
            return m_first;
        }

        const Second& second() const
        {
            return m_second;
        }

      private:

        First m_first;
        Second m_second;
    };

    /**
     * A kernel of any type behind one type: the scheme runs the whole loop over the rows of a table through one
     * indirect call. Used to hold schemes whose kernels differ in a container, or to choose one at run time.
     * Its operator() takes the raw values of the stencil and prepares them itself, which is slow: it is
     * there for the paths that do not run the table loop, and for composing.
     */
    template <std::size_t dim, std::size_t S, std::size_t n_comp, std::size_t output_n_comp, class T>
    class ErasedFluxKernel
    {
      public:

        using table_function = std::function<void(std::span<const detail::FluxRow<S>>, std::size_t, const T*, std::size_t, T*)>;
        using point_function = std::function<void(std::size_t, const std::array<const T*, S>&, double, T*)>;

        template <class Kernel>
            requires(flux_kernel<Kernel, T, S, dim> && !std::is_same_v<std::remove_cvref_t<Kernel>, ErasedFluxKernel>)
        explicit ErasedFluxKernel(Kernel kernel)
            : m_table(
                  [kernel](std::span<const detail::FluxRow<S>> rows, std::size_t d, const T* input, std::size_t n_cells, T* output)
                  {
                      detail::run_flux_rows<dim, S, n_comp, output_n_comp>(kernel, rows, d, input, n_cells, output);
                  })
            , m_point(
                  [kernel](std::size_t d, const std::array<const T*, S>& raw, double h, T* flux)
                  {
                      detail::with_flux_direction<dim>(d,
                                                       [&](auto direction)
                                                       {
                                                           detail::call_flux_kernel<S, n_comp>(kernel, direction, raw, h, flux);
                                                       });
                  })
        {
        }

        void operator()(std::size_t d, const std::array<const T*, S>& raw, double h, T* flux) const
        {
            m_point(d, raw, h, flux);
        }

        void run(std::span<const detail::FluxRow<S>> rows, std::size_t d, const T* input, std::size_t n_cells, T* output) const
        {
            m_table(rows, d, input, n_cells, output);
        }

      private:

        table_function m_table;
        point_function m_point;
    };
}
