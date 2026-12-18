// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>

namespace samurai
{
    namespace detail
    {
        /// Set when a decision that is true on part of a box only is converted to bool: the evaluation
        /// that follows took one branch, while the function takes both on the box.
        inline thread_local bool enclosure_undecided = false;

        // Below this magnitude, the residual of a product, a quotient or a square root may underflow:
        // it no longer tells whether the rounding went up or down.
        inline constexpr double enclosure_tiny = 0x1p-960;

        inline constexpr double enclosure_inf = std::numeric_limits<double>::infinity();
        inline constexpr double enclosure_max = std::numeric_limits<double>::max();

        inline double next_down(double v)
        {
            return std::nextafter(v, -enclosure_inf);
        }

        inline double next_up(double v)
        {
            return std::nextafter(v, enclosure_inf);
        }

        /// The lower bound of a rounded result `r` of finite operands that the residual cannot place.
        inline double overflowed_down(double r, bool finite_operands)
        {
            if (std::isnan(r))
            {
                return -enclosure_inf;
            }
            return (r > 0 && finite_operands) ? enclosure_max : r;
        }

        inline double overflowed_up(double r, bool finite_operands)
        {
            if (std::isnan(r))
            {
                return enclosure_inf;
            }
            return (r < 0 && finite_operands) ? -enclosure_max : r;
        }

        // The rounded sum and its exact error (TwoSum): s + err == a + b when nothing overflows.
        inline double sum_error(double a, double b, double s)
        {
            const double bb = s - a;
            return (a - (s - bb)) + (b - bb);
        }

        inline double add_down(double a, double b)
        {
            const double s = a + b;
            if (!std::isfinite(s))
            {
                return overflowed_down(s, std::isfinite(a) && std::isfinite(b));
            }
            return sum_error(a, b, s) < 0 ? next_down(s) : s;
        }

        inline double add_up(double a, double b)
        {
            const double s = a + b;
            if (!std::isfinite(s))
            {
                return overflowed_up(s, std::isfinite(a) && std::isfinite(b));
            }
            return sum_error(a, b, s) > 0 ? next_up(s) : s;
        }

        inline double mul_down(double a, double b)
        {
            const double p = a * b;
            if (!std::isfinite(p))
            {
                return overflowed_down(p, std::isfinite(a) && std::isfinite(b));
            }
            if (a == 0 || b == 0)
            {
                return p;
            }
            if (std::abs(p) < enclosure_tiny)
            {
                return next_down(p);
            }
            return std::fma(a, b, -p) < 0 ? next_down(p) : p;
        }

        inline double mul_up(double a, double b)
        {
            const double p = a * b;
            if (!std::isfinite(p))
            {
                return overflowed_up(p, std::isfinite(a) && std::isfinite(b));
            }
            if (a == 0 || b == 0)
            {
                return p;
            }
            if (std::abs(p) < enclosure_tiny)
            {
                return next_up(p);
            }
            return std::fma(a, b, -p) > 0 ? next_up(p) : p;
        }

        // a / b for b != 0: whether the exact quotient lies above (1), below (-1) or on (0) the rounded one.
        inline int quotient_side(double a, double b, double q)
        {
            const double r = std::fma(-q, b, a); // a - q b, exact
            if (r == 0)
            {
                return 0;
            }
            return ((r > 0) == (b > 0)) ? 1 : -1;
        }

        inline double div_down(double a, double b)
        {
            const double q = a / b;
            if (!std::isfinite(q))
            {
                return overflowed_down(q, std::isfinite(a));
            }
            if (a == 0)
            {
                return q;
            }
            if (std::abs(q) < enclosure_tiny || std::abs(a) < enclosure_tiny || !std::isfinite(b))
            {
                return next_down(q);
            }
            return quotient_side(a, b, q) < 0 ? next_down(q) : q;
        }

        inline double div_up(double a, double b)
        {
            const double q = a / b;
            if (!std::isfinite(q))
            {
                return overflowed_up(q, std::isfinite(a));
            }
            if (a == 0)
            {
                return q;
            }
            if (std::abs(q) < enclosure_tiny || std::abs(a) < enclosure_tiny || !std::isfinite(b))
            {
                return next_up(q);
            }
            return quotient_side(a, b, q) > 0 ? next_up(q) : q;
        }

        // sqrt(a) for a >= 0.
        inline double sqrt_down(double a)
        {
            const double s = std::sqrt(a);
            if (a == 0 || !std::isfinite(a))
            {
                return s;
            }
            if (a < enclosure_tiny)
            {
                return next_down(s);
            }
            return std::fma(-s, s, a) < 0 ? next_down(s) : s;
        }

        inline double sqrt_up(double a)
        {
            const double s = std::sqrt(a);
            if (a == 0 || !std::isfinite(a))
            {
                return s;
            }
            if (a < enclosure_tiny)
            {
                return next_up(s);
            }
            return std::fma(-s, s, a) > 0 ? next_up(s) : s;
        }

        inline double widen_down(double v, int ulps)
        {
            for (int i = 0; i < ulps; ++i)
            {
                v = next_down(v);
            }
            return v;
        }

        inline double widen_up(double v, int ulps)
        {
            for (int i = 0; i < ulps; ++i)
            {
                v = next_up(v);
            }
            return v;
        }
    }

    /// The truth value of a comparison between two enclosures over a box: true or false at every point of
    /// the box, or undecided when it depends on the point. `&&`, `||` and `!` follow Kleene's logic: false
    /// and undecided give false, so that a test such as `x > a && x < b` stays decided away from `a`.
    ///
    /// Converting an undecided value to bool sets a flag that the evaluation is not valid on the whole box.
    class decision
    {
      public:

        constexpr decision(bool value) noexcept // NOLINT(google-explicit-constructor)
            : m_state(value ? state::yes : state::no)
        {
        }

        static constexpr decision undecided() noexcept
        {
            return decision(state::undecided);
        }

        constexpr bool is_decided() const noexcept
        {
            return m_state != state::undecided;
        }

        explicit operator bool() const noexcept
        {
            if (m_state == state::undecided)
            {
                detail::enclosure_undecided = true;
            }
            return m_state == state::yes;
        }

        friend constexpr decision operator!(decision d) noexcept
        {
            switch (d.m_state)
            {
                case state::yes:
                    return decision(state::no);
                case state::no:
                    return decision(state::yes);
                default:
                    return d;
            }
        }

        friend constexpr decision operator&&(decision a, decision b) noexcept
        {
            if (a.m_state == state::no || b.m_state == state::no)
            {
                return decision(state::no);
            }
            if (a.m_state == state::yes && b.m_state == state::yes)
            {
                return decision(state::yes);
            }
            return undecided();
        }

        friend constexpr decision operator||(decision a, decision b) noexcept
        {
            if (a.m_state == state::yes || b.m_state == state::yes)
            {
                return decision(state::yes);
            }
            if (a.m_state == state::no && b.m_state == state::no)
            {
                return decision(state::no);
            }
            return undecided();
        }

      private:

        enum class state : unsigned char
        {
            no,
            yes,
            undecided
        };

        explicit constexpr decision(state s) noexcept
            : m_state(s)
        {
        }

        state m_state;
    };

    /// The values that an expression takes, in double precision, over a box of points: an initial
    /// condition evaluated on enclosures of the coordinates returns an enclosure of every value it returns
    /// for a point of the box.
    ///
    /// The bounds are rounded outwards, so the enclosure holds for any rounding of the double evaluation,
    /// a contraction into a fused multiply-add included. An enclosure built from a double is `invariant`:
    /// an expression of invariant operands only is computed by the same instructions from the same values
    /// at every point of the box, so it takes one value there, even when its bounds differ.
    ///
    /// The functions sqrt, abs, fabs, min, max, fmin, fmax, floor, ceil, exp and tanh are found by
    /// argument-dependent lookup: call them unqualified. exp and tanh assume a libm within 1 and 2 ulps of
    /// the exact value, and tanh assumes that tanh(x) is exactly 1 for x >= 22, as in the libms derived
    /// from fdlibm.
    class enclosure
    {
      public:

        /// The constant 0.
        constexpr enclosure() noexcept
            : enclosure(0.)
        {
        }

        constexpr enclosure(double value) noexcept // NOLINT(google-explicit-constructor)
            : m_lower(value)
            , m_upper(value)
            , m_invariant(true)
        {
        }

        /// The values from `lower` to `upper`, which depend on the point of the box.
        static constexpr enclosure varying(double lower, double upper) noexcept
        {
            return {lower, upper, false};
        }

        constexpr double lower() const noexcept
        {
            return m_lower;
        }

        constexpr double upper() const noexcept
        {
            return m_upper;
        }

        constexpr bool is_invariant() const noexcept
        {
            return m_invariant;
        }

        /// Whether the expression takes one value over the box, up to the sign of a zero.
        constexpr bool is_constant() const noexcept
        {
            return m_invariant || m_lower == m_upper;
        }

        friend enclosure operator+(const enclosure& a) noexcept
        {
            return a;
        }

        friend enclosure operator-(const enclosure& a) noexcept
        {
            return {-a.m_upper, -a.m_lower, a.m_invariant};
        }

        friend enclosure operator+(const enclosure& a, const enclosure& b) noexcept
        {
            return {detail::add_down(a.m_lower, b.m_lower), detail::add_up(a.m_upper, b.m_upper), a.m_invariant && b.m_invariant};
        }

        friend enclosure operator-(const enclosure& a, const enclosure& b) noexcept
        {
            return a + (-b);
        }

        friend enclosure operator*(const enclosure& a, const enclosure& b) noexcept
        {
            const std::array<double, 4> lower{detail::mul_down(a.m_lower, b.m_lower),
                                              detail::mul_down(a.m_lower, b.m_upper),
                                              detail::mul_down(a.m_upper, b.m_lower),
                                              detail::mul_down(a.m_upper, b.m_upper)};
            const std::array<double, 4> upper{detail::mul_up(a.m_lower, b.m_lower),
                                              detail::mul_up(a.m_lower, b.m_upper),
                                              detail::mul_up(a.m_upper, b.m_lower),
                                              detail::mul_up(a.m_upper, b.m_upper)};
            return {min4(lower), max4(upper), a.m_invariant && b.m_invariant};
        }

        friend enclosure operator/(const enclosure& a, const enclosure& b) noexcept
        {
            const bool invariant = a.m_invariant && b.m_invariant;
            if (!(b.m_lower > 0 || b.m_upper < 0))
            {
                return everything(invariant);
            }
            const std::array<double, 4> lower{detail::div_down(a.m_lower, b.m_lower),
                                              detail::div_down(a.m_lower, b.m_upper),
                                              detail::div_down(a.m_upper, b.m_lower),
                                              detail::div_down(a.m_upper, b.m_upper)};
            const std::array<double, 4> upper{detail::div_up(a.m_lower, b.m_lower),
                                              detail::div_up(a.m_lower, b.m_upper),
                                              detail::div_up(a.m_upper, b.m_lower),
                                              detail::div_up(a.m_upper, b.m_upper)};
            return {min4(lower), max4(upper), invariant};
        }

        enclosure& operator+=(const enclosure& other) noexcept
        {
            return *this = *this + other;
        }

        enclosure& operator-=(const enclosure& other) noexcept
        {
            return *this = *this - other;
        }

        enclosure& operator*=(const enclosure& other) noexcept
        {
            return *this = *this * other;
        }

        enclosure& operator/=(const enclosure& other) noexcept
        {
            return *this = *this / other;
        }

        friend decision operator<(const enclosure& a, const enclosure& b) noexcept
        {
            if (a.m_upper < b.m_lower)
            {
                return true;
            }
            if (a.m_lower >= b.m_upper)
            {
                return false;
            }
            return decision::undecided();
        }

        friend decision operator<=(const enclosure& a, const enclosure& b) noexcept
        {
            if (a.m_upper <= b.m_lower)
            {
                return true;
            }
            if (a.m_lower > b.m_upper)
            {
                return false;
            }
            return decision::undecided();
        }

        friend decision operator>(const enclosure& a, const enclosure& b) noexcept
        {
            return b < a;
        }

        friend decision operator>=(const enclosure& a, const enclosure& b) noexcept
        {
            return b <= a;
        }

        friend decision operator==(const enclosure& a, const enclosure& b) noexcept
        {
            if (a.m_lower == a.m_upper && b.m_lower == b.m_upper && a.m_lower == b.m_lower)
            {
                return true;
            }
            if (a.m_upper < b.m_lower || b.m_upper < a.m_lower)
            {
                return false;
            }
            return decision::undecided();
        }

        friend decision operator!=(const enclosure& a, const enclosure& b) noexcept
        {
            return !(a == b);
        }

        friend enclosure sqrt(const enclosure& a) noexcept
        {
            if (!(a.m_lower >= 0))
            {
                return everything(a.m_invariant);
            }
            return {detail::sqrt_down(a.m_lower), detail::sqrt_up(a.m_upper), a.m_invariant};
        }

        friend enclosure abs(const enclosure& a) noexcept
        {
            if (a.m_lower >= 0)
            {
                return {std::abs(a.m_lower), std::abs(a.m_upper), a.m_invariant};
            }
            if (a.m_upper <= 0)
            {
                return {std::abs(a.m_upper), std::abs(a.m_lower), a.m_invariant};
            }
            return {0., std::max(-a.m_lower, a.m_upper), a.m_invariant};
        }

        friend enclosure fabs(const enclosure& a) noexcept
        {
            return abs(a);
        }

        friend enclosure min(const enclosure& a, const enclosure& b) noexcept
        {
            return {std::min(a.m_lower, b.m_lower), std::min(a.m_upper, b.m_upper), a.m_invariant && b.m_invariant};
        }

        friend enclosure max(const enclosure& a, const enclosure& b) noexcept
        {
            return {std::max(a.m_lower, b.m_lower), std::max(a.m_upper, b.m_upper), a.m_invariant && b.m_invariant};
        }

        friend enclosure fmin(const enclosure& a, const enclosure& b) noexcept
        {
            return min(a, b);
        }

        friend enclosure fmax(const enclosure& a, const enclosure& b) noexcept
        {
            return max(a, b);
        }

        friend enclosure floor(const enclosure& a) noexcept
        {
            return {std::floor(a.m_lower), std::floor(a.m_upper), a.m_invariant};
        }

        friend enclosure ceil(const enclosure& a) noexcept
        {
            return {std::ceil(a.m_lower), std::ceil(a.m_upper), a.m_invariant};
        }

        friend enclosure exp(const enclosure& a) noexcept
        {
            return {std::max(detail::widen_down(std::exp(a.m_lower), 2), 0.), detail::widen_up(std::exp(a.m_upper), 2), a.m_invariant};
        }

        friend enclosure tanh(const enclosure& a) noexcept
        {
            constexpr double saturation = 22;
            if (a.m_lower >= saturation && std::tanh(a.m_lower) == 1.)
            {
                return {1., 1., a.m_invariant};
            }
            if (a.m_upper <= -saturation && std::tanh(a.m_upper) == -1.)
            {
                return {-1., -1., a.m_invariant};
            }
            return {std::max(detail::widen_down(std::tanh(a.m_lower), 4), -1.),
                    std::min(detail::widen_up(std::tanh(a.m_upper), 4), 1.),
                    a.m_invariant};
        }

      private:

        constexpr enclosure(double lower, double upper, bool invariant) noexcept
            : m_lower(lower)
            , m_upper(upper)
            , m_invariant(invariant)
        {
        }

        static constexpr enclosure everything(bool invariant) noexcept
        {
            return {-detail::enclosure_inf, detail::enclosure_inf, invariant};
        }

        static double min4(const std::array<double, 4>& v) noexcept
        {
            return std::min(std::min(v[0], v[1]), std::min(v[2], v[3]));
        }

        static double max4(const std::array<double, 4>& v) noexcept
        {
            return std::max(std::max(v[0], v[1]), std::max(v[2], v[3]));
        }

        double m_lower;
        double m_upper;
        bool m_invariant;
    };

    /// The coordinates of a box, the argument of an initial condition evaluated with enclosures. It is read
    /// as the double coordinates are, with `x[d]` or `x(d)`.
    template <std::size_t dim>
    class enclosure_point
    {
      public:

        explicit enclosure_point(const std::array<enclosure, dim>& coordinates)
            : m_coordinates(coordinates)
        {
        }

        const enclosure& operator[](std::size_t d) const
        {
            return m_coordinates[d];
        }

        const enclosure& operator()(std::size_t d) const
        {
            return m_coordinates[d];
        }

        static constexpr std::size_t size() noexcept
        {
            return dim;
        }

      private:

        std::array<enclosure, dim> m_coordinates;
    };
}
