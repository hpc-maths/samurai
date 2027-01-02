// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>

#include "../../algorithm.hpp"
#include "multiresolution.hpp"

// Projection of a function on a discontinuous Galerkin field, and distances between solutions.
namespace samurai::dg
{
    namespace detail
    {
        /// Calls f(xi, weight) for the points of a composite Gauss quadrature of the reference cell, with
        /// n_sub subintervals per direction. The weights sum to 1.
        template <std::size_t dim, std::size_t nq, class Func>
        void for_each_composite_point(const GaussQuadrature<nq>& quadrature, std::size_t n_sub, Func&& f)
        {
            const std::size_t per_direction = n_sub * nq;
            for (std::size_t k = 0; k < ipow(per_direction, dim); ++k)
            {
                std::array<double, dim> xi;
                double weight    = 1.;
                std::size_t rest = k;
                for (std::size_t d = 0; d < dim; ++d, rest /= per_direction)
                {
                    const std::size_t q = (rest % per_direction) % nq;
                    const std::size_t s = (rest % per_direction) / nq;
                    xi[d]               = (static_cast<double>(s) + quadrature.points[q]) / static_cast<double>(n_sub);
                    weight *= quadrature.weights[q] / static_cast<double>(n_sub);
                }
                f(xi, weight);
            }
        }

        /// The sum over the MPI ranks.
        inline double global_sum(double value)
        {
#ifdef SAMURAI_WITH_MPI
            return mpi::all_reduce(mpi::communicator(), value, std::plus<double>());
#else
            return value;
#endif
        }

        template <class Cell, std::size_t dim>
        std::array<double, dim> physical_point(const Cell& cell, const std::array<double, dim>& xi)
        {
            std::array<double, dim> x{};
            for (std::size_t d = 0; d < dim; ++d)
            {
                x[d] = cell.corner(d) + cell.length * xi[d];
            }
            return x;
        }
    }

    /// u = L2 projection of the function f(x), x being a std::array<double, dim>, on each cell. The quadrature
    /// uses n_sub subintervals per direction: take several for a discontinuous function.
    template <std::size_t degree, class Field, class Func>
        requires dg_field<degree, Field>
    void project(Field& u, Func&& f, std::size_t n_sub = 1)
    {
        constexpr std::size_t dim = Field::dim;
        constexpr std::size_t n   = Field::n_comp;
        const GaussQuadrature<degree + 3> quadrature;

        for_each_cell(u.mesh(),
                      [&](const auto& cell)
                      {
                          double* coefficients = u.data() + static_cast<std::size_t>(cell.index) * n;
                          std::fill_n(coefficients, n, 0.);
                          detail::for_each_composite_point<dim>(quadrature,
                                                                n_sub,
                                                                [&](const auto& xi, double weight)
                                                                {
                                                                    const double value = weight * f(detail::physical_point(cell, xi));
                                                                    for (std::size_t m = 0; m < n; ++m)
                                                                    {
                                                                        double phi       = value;
                                                                        std::size_t rest = m;
                                                                        for (std::size_t d = 0; d < dim; ++d, rest /= degree + 1)
                                                                        {
                                                                            phi *= legendre(rest % (degree + 1), xi[d]).value;
                                                                        }
                                                                        coefficients[m] += phi;
                                                                    }
                                                                });
                      });
    }

    /// Integral of |u - f| over the domain, with as many quadrature points on a coarse cell as on the cells of
    /// the finest level that it covers.
    template <std::size_t degree, class Field, class Func>
        requires dg_field<degree, Field>
    double l1_error(const Field& u, Func&& f)
    {
        constexpr std::size_t dim = Field::dim;
        const GaussQuadrature<degree + 3> quadrature;
        const std::size_t max_level = u.mesh().max_level();

        double error = 0.;
        for_each_cell(u.mesh(),
                      [&](const auto& cell)
                      {
                          const double* coefficients = u.data() + static_cast<std::size_t>(cell.index) * Field::n_comp;
                          double mean                = 0.;
                          detail::for_each_composite_point<dim>(
                              quadrature,
                              std::size_t{1} << (max_level - cell.level),
                              [&](const auto& xi, double weight)
                              {
                                  mean += weight * std::abs(evaluate<degree>(coefficients, xi) - f(detail::physical_point(cell, xi)));
                              });
                          error += mean * std::pow(cell.length, dim);
                      });
        return detail::global_sum(error);
    }

    /// Integral of |u - reference| over the domain, where `reference` lives on a mesh whose cells all have
    /// the finest level of the mesh of u. This is the perturbation error of the adaptive scheme. With MPI, the
    /// two meshes must have the same partition.
    template <std::size_t degree, class Field>
        requires dg_field<degree, Field>
    double l1_distance(const Field& u, const Field& reference)
    {
        constexpr std::size_t dim = Field::dim;
        constexpr std::size_t n   = Field::n_comp;
        const GaussQuadrature<degree + 3> quadrature;
        const std::size_t max_level = reference.mesh().max_level();

        double error = 0.;

        // the coefficients of u on the descendants of a cell at max_level
        const auto add_distance = [&](auto&& self, std::size_t level, const auto& indices, const double* coefficients) -> void
        {
            if (level == max_level)
            {
                const auto index   = static_cast<std::size_t>(reference.mesh().get_index(level, indices));
                const double* fine = reference.data() + index * n;
                std::array<double, n> difference;
                for (std::size_t m = 0; m < n; ++m)
                {
                    difference[m] = coefficients[m] - fine[m];
                }
                double mean = 0.;
                detail::for_each_composite_point<dim>(quadrature,
                                                      1,
                                                      [&](const auto& xi, double weight)
                                                      {
                                                          mean += weight * std::abs(evaluate<degree>(difference.data(), xi));
                                                      });
                error += mean * std::pow(reference.mesh().cell_length(level), dim);
                return;
            }
            for (std::size_t c = 0; c < (std::size_t{1} << dim); ++c)
            {
                std::array<std::size_t, dim> child;
                auto child_indices = indices;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    child[d]         = (c >> d) & 1;
                    child_indices[d] = 2 * indices[d] + static_cast<int>(child[d]);
                }
                std::array<double, n> on_child;
                prolongate<degree>(child, coefficients, on_child.data());
                self(self, level + 1, child_indices, on_child.data());
            }
        };

        for_each_cell(u.mesh(),
                      [&](const auto& cell)
                      {
                          xt::xtensor_fixed<int, xt::xshape<dim>> indices = cell.indices;
                          add_distance(add_distance, cell.level, indices, u.data() + static_cast<std::size_t>(cell.index) * n);
                      });
        return detail::global_sum(error);
    }

    /// Integral of u over the domain.
    template <class Field>
    double integral(const Field& u)
    {
        double sum = 0.;
        for_each_cell(u.mesh(),
                      [&](const auto& cell)
                      {
                          sum += u.data()[static_cast<std::size_t>(cell.index) * Field::n_comp] * std::pow(cell.length, Field::dim);
                      });
        return detail::global_sum(sum);
    }
}
