// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>

// The polynomial basis of the discontinuous Galerkin schemes, and the kernels that apply
// one-dimensional matrices along the axes of a tensor-product cell.
//
// A cell K = corner + h [0, 1]^dim carries the (p + 1)^dim coefficients of a polynomial of Q_p:
//     u(corner + h xi) = sum_m u_m phi_m(xi),    phi_m(xi) = prod_d phi_{i_d}(xi_d),    m = sum_d i_d (p + 1)^d,
// where the phi_i are the Legendre polynomials orthonormal on [0, 1]. The basis is not scaled
// with the size of the cell: the coefficient 0 is the mean of u over the cell, at every level.
namespace samurai::dg
{
    constexpr std::size_t ipow(std::size_t base, std::size_t exponent)
    {
        return exponent == 0 ? 1 : base * ipow(base, exponent - 1);
    }

    /// Number of coefficients of a cell: the dimension of Q_p.
    template <std::size_t dim, std::size_t degree>
    inline constexpr std::size_t n_modes = ipow(degree + 1, dim);

    /// phi_i(xi) = sqrt(2 i + 1) P_i(2 xi - 1) and its derivative.
    struct LegendreValue
    {
        double value;
        double derivative;
    };

    inline LegendreValue legendre(std::size_t i, double xi)
    {
        const double t = 2. * xi - 1.;
        double p0      = 1.;
        double p1      = t;
        double d0      = 0.;
        double d1      = 1.;
        if (i == 0)
        {
            return {1., 0.};
        }
        for (std::size_t n = 1; n < i; ++n)
        {
            const auto k    = static_cast<double>(n);
            const double p2 = ((2. * k + 1.) * t * p1 - k * p0) / (k + 1.);
            const double d2 = d0 + (2. * k + 1.) * p1;
            p0              = p1;
            p1              = p2;
            d0              = d1;
            d1              = d2;
        }
        const double scale = std::sqrt(2. * static_cast<double>(i) + 1.);
        return {scale * p1, 2. * scale * d1};
    }

    /// Gauss-Legendre quadrature with n points on [0, 1], exact up to the degree 2 n - 1.
    template <std::size_t n>
    struct GaussQuadrature
    {
        std::array<double, n> points;
        std::array<double, n> weights;

        GaussQuadrature()
        {
            for (std::size_t q = 0; q < n; ++q)
            {
                // Newton iterations on P_n from the Chebyshev guess
                double xi = 0.5 * (1. - std::cos(std::numbers::pi * (static_cast<double>(q) + 0.75) / (static_cast<double>(n) + 0.5)));
                for (std::size_t it = 0; it < 50; ++it)
                {
                    const auto phi  = legendre(n, xi);
                    const double dx = phi.value / phi.derivative;
                    xi -= dx;
                    if (std::abs(dx) < 1e-16)
                    {
                        break;
                    }
                }
                // phi_n = sqrt(2 n + 1) P_n: the factor 2 n + 1 comes from this scaling
                const double derivative = legendre(n, xi).derivative;
                points[q]               = xi;
                weights[q]              = (2. * static_cast<double>(n) + 1.) / (xi * (1. - xi) * derivative * derivative);
            }
        }
    };

    /// The one-dimensional matrices of the basis of degree p, stored by rows.
    template <std::size_t degree>
    struct Basis
    {
        static constexpr std::size_t n  = degree + 1;
        static constexpr std::size_t nq = degree + 2;

        GaussQuadrature<nq> quadrature;
        /// phi[q * n + i] = phi_i(xi_q)
        std::array<double, nq * n> phi;
        /// phi_w[i * nq + q] = w_q phi_i(xi_q)
        std::array<double, n * nq> phi_w;
        /// dphi_w[i * nq + q] = w_q phi_i'(xi_q)
        std::array<double, n * nq> dphi_w;
        /// trace[s][i] = phi_i(s): the values at the lower (0) and upper (1) end of the cell
        std::array<std::array<double, n>, 2> trace;
        /// prolongation[c][k * n + i] = int phi_i((xi + c) / 2) phi_k(xi) dxi: from a parent to its child c (exact)
        std::array<std::array<double, n * n>, 2> prolongation;
        /// restriction[c] = transpose(prolongation[c]) / 2: u_parent = sum_c restriction[c] u_c (L2 projection)
        std::array<std::array<double, n * n>, 2> restriction;

        static const Basis& get()
        {
            static const Basis basis;
            return basis;
        }

      private:

        Basis()
        {
            for (std::size_t i = 0; i < n; ++i)
            {
                trace[0][i] = legendre(i, 0.).value;
                trace[1][i] = legendre(i, 1.).value;
                for (std::size_t q = 0; q < nq; ++q)
                {
                    const auto f       = legendre(i, quadrature.points[q]);
                    phi[q * n + i]     = f.value;
                    phi_w[i * nq + q]  = quadrature.weights[q] * f.value;
                    dphi_w[i * nq + q] = quadrature.weights[q] * f.derivative;
                }
            }
            for (std::size_t c = 0; c < 2; ++c)
            {
                for (std::size_t k = 0; k < n; ++k)
                {
                    for (std::size_t i = 0; i < n; ++i)
                    {
                        double integral = 0.;
                        for (std::size_t q = 0; q < nq; ++q)
                        {
                            integral += phi_w[k * nq + q] * legendre(i, 0.5 * (quadrature.points[q] + static_cast<double>(c))).value;
                        }
                        prolongation[c][k * n + i] = integral;
                        restriction[c][i * n + k]  = 0.5 * integral;
                    }
                }
            }
        }
    };

    namespace detail
    {
        // out = M in along one axis of a tensor: M has n_out rows and n_in columns, `before` is the
        // number of entries of the axes that change faster, `after` of those that change slower.
        template <std::size_t before, std::size_t n_in, std::size_t n_out, std::size_t after>
        inline void apply_axis(const double* matrix, const double* in, double* out)
        {
            for (std::size_t a = 0; a < after; ++a)
            {
                for (std::size_t o = 0; o < n_out; ++o)
                {
                    double* to = out + before * (o + n_out * a);
                    for (std::size_t b = 0; b < before; ++b)
                    {
                        to[b] = 0.;
                    }
                    for (std::size_t k = 0; k < n_in; ++k)
                    {
                        const double* from = in + before * (k + n_in * a);
                        const double m     = matrix[o * n_in + k];
                        for (std::size_t b = 0; b < before; ++b)
                        {
                            to[b] += m * from[b];
                        }
                    }
                }
            }
        }
    }

    /// Applies matrices[d] along each axis d of a tensor. Every axis goes from n_in to n_out entries,
    /// except the axis `special` (none when special == dim), which goes from special_in to special_out.
    template <std::size_t n_in,
              std::size_t n_out,
              std::size_t special     = std::size_t(-1),
              std::size_t special_in  = 1,
              std::size_t special_out = 1,
              std::size_t axis        = 0,
              std::size_t dim>
    inline void apply_tensor(const std::array<const double*, dim>& matrices, const double* in, double* out)
    {
        constexpr auto size_in = [](std::size_t d)
        {
            return d == special ? special_in : n_in;
        };
        constexpr auto size_out = [](std::size_t d)
        {
            return d == special ? special_out : n_out;
        };
        constexpr std::size_t before = [&]()
        {
            std::size_t size = 1;
            for (std::size_t d = 0; d < axis; ++d)
            {
                size *= size_out(d);
            }
            return size;
        }();
        constexpr std::size_t after = [&]()
        {
            std::size_t size = 1;
            for (std::size_t d = axis + 1; d < dim; ++d)
            {
                size *= size_in(d);
            }
            return size;
        }();
        if constexpr (axis + 1 == dim)
        {
            detail::apply_axis<before, size_in(axis), size_out(axis), after>(matrices[axis], in, out);
        }
        else
        {
            std::array<double, before * size_out(axis) * after> next;
            detail::apply_axis<before, size_in(axis), size_out(axis), after>(matrices[axis], in, next.data());
            apply_tensor<n_in, n_out, special, special_in, special_out, axis + 1>(matrices, next.data(), out);
        }
    }

    /// Coefficients of the polynomial of a parent on its child `child` (child[d] = 0 or 1): exact.
    template <std::size_t degree, std::size_t dim>
    inline void prolongate(const std::array<std::size_t, dim>& child, const double* parent, double* out)
    {
        const auto& basis = Basis<degree>::get();
        std::array<const double*, dim> matrices;
        for (std::size_t d = 0; d < dim; ++d)
        {
            matrices[d] = basis.prolongation[child[d]].data();
        }
        apply_tensor<degree + 1, degree + 1>(matrices, parent, out);
    }

    /// Contribution of the child `child` to the L2 projection on its parent: the projection is the sum
    /// over the children. Also carries the residual of a child, tested on its own basis, to its parent.
    template <std::size_t degree, std::size_t dim>
    inline void restrict_from_child(const std::array<std::size_t, dim>& child, const double* in, double* out)
    {
        const auto& basis = Basis<degree>::get();
        std::array<const double*, dim> matrices;
        for (std::size_t d = 0; d < dim; ++d)
        {
            matrices[d] = basis.restriction[child[d]].data();
        }
        apply_tensor<degree + 1, degree + 1>(matrices, in, out);
    }

    /// Value of the polynomial of coefficients `u` at the point xi of the reference cell.
    template <std::size_t degree, std::size_t dim>
    inline double evaluate(const double* u, const std::array<double, dim>& xi)
    {
        std::array<std::array<double, degree + 1>, dim> values;
        std::array<const double*, dim> matrices;
        for (std::size_t d = 0; d < dim; ++d)
        {
            for (std::size_t i = 0; i <= degree; ++i)
            {
                values[d][i] = legendre(i, xi[d]).value;
            }
            matrices[d] = values[d].data();
        }
        double out;
        apply_tensor<degree + 1, 1>(matrices, u, &out);
        return out;
    }
}
