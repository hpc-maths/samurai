// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <numeric>

/**
 * Exact signs for the queries on a surface.
 *
 * A query segment can pass exactly through an edge or a vertex of the surface, or end on a facet: the cell
 * centers and the vertices of a surface file are often aligned. Every point of a query is therefore taken as
 * shifted by the same infinitesimal vector (e, e^2, e^3): the shift only matters when a sign is zero, and it
 * then gives the answer of a point beside the edge. The signs are those of exact arithmetic, so a segment
 * that meets an edge shared by two facets crosses exactly one of them, and all the MPI ranks find the same.
 *
 * A sign is computed in floating point first. The exact evaluation (sums of non-overlapping doubles, as in
 * Shewchuk, "Adaptive Precision Floating-Point Arithmetic and Fast Robust Geometric Predicates", 1997) only
 * runs when the rounding error could change the sign.
 *
 * The coordinates are 0 or have a magnitude between `min_coordinate` and `max_coordinate`: the products of three
 * of them, and their rounding errors, are then doubles.
 */
namespace samurai::detail::exact
{
    inline constexpr double min_coordinate = 1e-90;
    inline constexpr double max_coordinate = 1e100;

    /// Below it, a product of three differences of coordinates may have lost digits.
    inline constexpr double smallest_product = 1e-300;

    /// A sum below this fraction of its terms is computed again without rounding when its digits matter. The
    /// others have a relative error below 16 epsilon / cancellation, about 4e-12.
    inline constexpr double cancellation = 1e-3;

    inline int sign(double x)
    {
        return (x > 0.) - (x < 0.);
    }

    /// The exact sum of at most `capacity` doubles, held as non-overlapping doubles of increasing magnitude.
    template <std::size_t capacity>
    class ExactSum
    {
      public:

        void add(double x)
        {
            std::size_t kept = 0;
            for (std::size_t i = 0; i < m_size; ++i)
            {
                const double sum     = x + m_terms[i];
                const double shifted = sum - x;
                const double error   = (x - (sum - shifted)) + (m_terms[i] - shifted);
                if (error != 0.)
                {
                    m_terms[kept++] = error;
                }
                x = sum;
            }
            if (x != 0.)
            {
                m_terms[kept++] = x;
            }
            m_size = kept;
        }

        void add_product(double a, double b)
        {
            const double p = a * b;
            add(std::fma(a, b, -p));
            add(p);
        }

        void add_product(double a, double b, double c)
        {
            const double p = a * b;
            add_product(std::fma(a, b, -p), c);
            add_product(p, c);
        }

        int sign() const
        {
            return m_size == 0 ? 0 : exact::sign(m_terms[m_size - 1]);
        }

        /// The sum rounded to a double.
        double value() const
        {
            return std::accumulate(m_terms.begin(), m_terms.begin() + static_cast<std::ptrdiff_t>(m_size), 0.);
        }

      private:

        std::array<double, capacity> m_terms{};
        std::size_t m_size = 0;
    };

    /// (a1 - a0) (b1 - b0) - (c1 - c0) (d1 - d0), without rounding.
    inline ExactSum<16> exact_minor(double a1, double a0, double b1, double b0, double c1, double c0, double d1, double d0)
    {
        ExactSum<16> sum;
        sum.add_product(a1, b1);
        sum.add_product(-a1, b0);
        sum.add_product(-a0, b1);
        sum.add_product(a0, b0);
        sum.add_product(-c1, d1);
        sum.add_product(c1, d0);
        sum.add_product(c0, d1);
        sum.add_product(-c0, d0);
        return sum;
    }

    /// Sign of (a1 - a0) (b1 - b0) - (c1 - c0) (d1 - d0).
    inline int sign_of_minor(double a1, double a0, double b1, double b0, double c1, double c0, double d1, double d0)
    {
        const double left  = (a1 - a0) * (b1 - b0);
        const double right = (c1 - c0) * (d1 - d0);
        const double value = left - right;
        if (std::abs(value) > 4. * std::numeric_limits<double>::epsilon() * (std::abs(left) + std::abs(right)))
        {
            return sign(value);
        }
        return exact_minor(a1, a0, b1, b0, c1, c0, d1, d0).sign();
    }

    /// (a1 - a0) (b1 - b0) - (c1 - c0) (d1 - d0), with correct digits even when the two products nearly cancel.
    inline double minor(double a1, double a0, double b1, double b0, double c1, double c0, double d1, double d0)
    {
        const double left  = (a1 - a0) * (b1 - b0);
        const double right = (c1 - c0) * (d1 - d0);
        const double value = left - right;
        return std::abs(value) > cancellation * (std::abs(left) + std::abs(right)) ? value
                                                                                   : exact_minor(a1, a0, b1, b0, c1, c0, d1, d0).value();
    }

    using vec2 = std::array<double, 2>;
    using vec3 = std::array<double, 3>;

    /// Sign of the component k of (u1 - u0) x (v1 - v0).
    inline int sign_of_cross(const vec3& u1, const vec3& u0, const vec3& v1, const vec3& v0, std::size_t k)
    {
        const std::size_t i = (k + 1) % 3;
        const std::size_t j = (k + 2) % 3;
        return sign_of_minor(u1[i], u0[i], v1[j], v0[j], u1[j], u0[j], v1[i], v0[i]);
    }

    /// det(b - a, c - a, d - a), without rounding.
    inline ExactSum<96> exact_volume(const vec3& a, const vec3& b, const vec3& c, const vec3& d)
    {
        // det(b, c, d) - det(a, c, d) + det(a, b, d) - det(a, b, c)
        ExactSum<96> sum;
        auto add_determinant = [&](double factor, const vec3& u, const vec3& v, const vec3& w)
        {
            for (std::size_t k = 0; k < 3; ++k)
            {
                const std::size_t i = (k + 1) % 3;
                const std::size_t j = (k + 2) % 3;
                sum.add_product(factor * u[k], v[i], w[j]);
                sum.add_product(-factor * u[k], v[j], w[i]);
            }
        };
        add_determinant(1., b, c, d);
        add_determinant(-1., a, c, d);
        add_determinant(1., a, b, d);
        add_determinant(-1., a, b, c);
        return sum;
    }

    struct RoundedVolume
    {
        double value;
        double magnitude;
    };

    /// det(b - a, c - a, d - a) in floating point, and the sum of the magnitudes of its terms.
    inline RoundedVolume rounded_volume(const vec3& a, const vec3& b, const vec3& c, const vec3& d)
    {
        double value     = 0.;
        double magnitude = 0.;
        for (std::size_t k = 0; k < 3; ++k)
        {
            const std::size_t i = (k + 1) % 3;
            const std::size_t j = (k + 2) % 3;
            const double left   = (c[i] - a[i]) * (d[j] - a[j]);
            const double right  = (c[j] - a[j]) * (d[i] - a[i]);
            value += (b[k] - a[k]) * (left - right);
            magnitude += std::abs(b[k] - a[k]) * (std::abs(left) + std::abs(right));
        }
        return {value, magnitude};
    }

    /// Sign of det(b - a, c - a, d - a).
    inline int sign_of_volume(const vec3& a, const vec3& b, const vec3& c, const vec3& d)
    {
        const auto [value, magnitude] = rounded_volume(a, b, c, d);
        if (std::abs(value) > 16. * std::numeric_limits<double>::epsilon() * magnitude + smallest_product)
        {
            return sign(value);
        }
        return exact_volume(a, b, c, d).sign();
    }

    /// det(b - a, c - a, d - a), with correct digits even when its terms nearly cancel.
    inline double volume(const vec3& a, const vec3& b, const vec3& c, const vec3& d)
    {
        const auto [value, magnitude] = rounded_volume(a, b, c, d);
        return std::abs(value) > cancellation * magnitude + smallest_product ? value : exact_volume(a, b, c, d).value();
    }

    /// Side of the facet on which the shifted point p lies: 1 on the side of its normal, -1 on the other,
    /// 0 for a facet without area. The normal of [a, b] points to the right when going from a to b, and the
    /// one of (a, b, c) along (b - a) x (c - a).
    inline int side_of_facet(const std::array<vec2, 2>& f, const vec2& p)
    {
        const auto& [a, b] = f;
        if (const int s = sign_of_minor(p[0], a[0], b[1], a[1], p[1], a[1], b[0], a[0]); s != 0)
        {
            return s;
        }
        if (const int s = sign(b[1] - a[1]); s != 0)
        {
            return s;
        }
        return sign(a[0] - b[0]);
    }

    inline int side_of_facet(const std::array<vec3, 3>& f, const vec3& p)
    {
        const auto& [a, b, c] = f;
        int s                 = sign_of_volume(a, b, c, p);
        for (std::size_t k = 0; s == 0 && k < 3; ++k)
        {
            s = sign_of_cross(b, a, c, a, k);
        }
        return s;
    }

    /// Where the segment from p to q crosses the plane of a facet, from 0 at p to 1 at q. The points must be on
    /// different sides. The error is below 2e-12, even when the segment is almost parallel to the facet.
    inline double position_on_segment(const std::array<vec2, 2>& f, const vec2& p, const vec2& q)
    {
        const auto& [a, b] = f;
        const double at_p  = minor(p[0], a[0], b[1], a[1], p[1], a[1], b[0], a[0]);
        const double at_q  = minor(q[0], a[0], b[1], a[1], q[1], a[1], b[0], a[0]);
        return at_p / (at_p - at_q);
    }

    inline double position_on_segment(const std::array<vec3, 3>& f, const vec3& p, const vec3& q)
    {
        const double at_p = volume(f[0], f[1], f[2], p);
        const double at_q = volume(f[0], f[1], f[2], q);
        return at_p / (at_p - at_q);
    }

    /// Whether the line through the shifted points p and q goes through the facet.
    inline bool line_meets_facet(const std::array<vec2, 2>& f, const vec2& p, const vec2& q)
    {
        auto side = [&](const vec2& a)
        {
            if (const int s = sign_of_minor(q[0], p[0], a[1], p[1], q[1], p[1], a[0], p[0]); s != 0)
            {
                return s;
            }
            if (const int s = sign(q[1] - p[1]); s != 0)
            {
                return s;
            }
            return sign(p[0] - q[0]);
        };
        return side(f[0]) * side(f[1]) < 0;
    }

    inline bool line_meets_facet(const std::array<vec3, 3>& f, const vec3& p, const vec3& q)
    {
        auto side = [&](const vec3& a, const vec3& b)
        {
            int s = sign_of_volume(p, q, a, b);
            for (std::size_t k = 0; s == 0 && k < 3; ++k)
            {
                s = sign_of_cross(a, b, q, p, k);
            }
            return s;
        };
        const int s = side(f[0], f[1]);
        return s != 0 && side(f[1], f[2]) == s && side(f[2], f[0]) == s;
    }
}
