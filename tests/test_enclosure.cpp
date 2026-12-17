#include <array>
#include <cmath>
#include <limits>
#include <random>

#include <gtest/gtest.h>

#include <samurai/numeric/enclosure.hpp>

namespace samurai
{
    namespace
    {
        // A point of the double evaluation, read as an enclosure_point is.
        struct point
        {
            std::array<double, 2> x;

            double operator[](std::size_t d) const
            {
                return x[d];
            }
        };

        // Initial conditions written once, for points and for boxes.
        auto disc(const auto& x)
        {
            auto r2 = (x[0] - 0.31) * (x[0] - 0.31) + (x[1] - 0.47) * (x[1] - 0.47);
            return r2 < 0.04 ? 1000.1 : 0.1;
        }

        auto rectangle(const auto& x)
        {
            return (x[0] > 0.2 && x[0] < 0.6 && x[1] > 0.3 && x[1] < 0.7) ? 2. : 0.;
        }

        // Plateau values computed from inexact products of constants.
        auto riemann(const auto& x)
        {
            const double rho = x[0] < 0.5 ? 1. : 0.125;
            const double p   = x[0] < 0.5 ? 1. : 0.1;
            const double u   = x[1] < 0.37 ? 0.75 : -0.3;
            return p / 0.4 + 0.5 * rho * u * u;
        }

        auto front(const auto& x)
        {
            auto r = sqrt((x[0] - 0.5) * (x[0] - 0.5) + (x[1] - 0.5) * (x[1] - 0.5));
            return 0.5 * (1. + tanh((0.3 - r) / 0.01));
        }

        auto stripes(const auto& x)
        {
            return floor(x[0] * 8. + x[1] * 3.);
        }

        // The evaluation of `f` on the box [lower, upper]: its enclosure, and whether it is valid on the
        // whole box.
        template <class F>
        std::pair<enclosure, bool> on_box(F f, const std::array<double, 2>& lower, const std::array<double, 2>& upper)
        {
            detail::enclosure_undecided = false;
            const enclosure value = f(enclosure_point<2>({enclosure::varying(lower[0], upper[0]), enclosure::varying(lower[1], upper[1])}));
            return {value, !detail::enclosure_undecided};
        }

        // On random boxes, every double evaluation lies in the enclosure, and a box where the evaluation is
        // constant gives one double at every point.
        template <class F>
        void check_soundness(F f, int boxes)
        {
            std::mt19937_64 generator(7);
            std::uniform_real_distribution<double> unit(0., 1.);
            std::uniform_real_distribution<double> log_width(-17., -1.);
            for (int b = 0; b < boxes; ++b)
            {
                std::array<double, 2> lower;
                std::array<double, 2> upper;
                for (std::size_t d = 0; d < 2; ++d)
                {
                    lower[d] = unit(generator);
                    upper[d] = lower[d] + std::pow(10., log_width(generator));
                }
                const auto [value, valid] = on_box(f, lower, upper);
                const bool constant       = valid && value.is_constant();
                double first              = 0;
                for (int k = 0; k < 20; ++k)
                {
                    point x;
                    for (std::size_t d = 0; d < 2; ++d)
                    {
                        x.x[d] = k == 0 ? lower[d]
                                        : (k == 1 ? upper[d] : std::min(lower[d] + (upper[d] - lower[d]) * unit(generator), upper[d]));
                    }
                    const double v = f(x);
                    if (valid)
                    {
                        ASSERT_TRUE(v >= value.lower() && v <= value.upper())
                            << "box " << b << ": " << v << " outside [" << value.lower() << ", " << value.upper() << "]";
                    }
                    if (constant)
                    {
                        if (k == 0)
                        {
                            first = v;
                        }
                        ASSERT_EQ(v, first) << "box " << b << " is constant but takes two values";
                    }
                }
            }
        }
    }

    TEST(enclosure, arithmetic_is_rounded_outwards)
    {
        const enclosure third = enclosure(1.) / enclosure(3.);
        EXPECT_LT(third.lower(), third.upper());
        EXPECT_LE(third.lower(), 1. / 3.);
        EXPECT_GE(third.upper(), 1. / 3.);
        // Exact operations keep a single double.
        const enclosure half = enclosure(1.) / enclosure(2.);
        EXPECT_EQ(half.lower(), 0.5);
        EXPECT_EQ(half.upper(), 0.5);
        const enclosure sum = enclosure(0.1) + enclosure(0.2);
        EXPECT_LE(sum.lower(), 0.1 + 0.2);
        EXPECT_GE(sum.upper(), 0.1 + 0.2);
        // a * b + c contracted into one rounding stays inside.
        const double a        = 0.1;
        const double b        = 3.3;
        const double c        = -0.33;
        const enclosure fused = enclosure(a) * enclosure(b) + enclosure(c);
        EXPECT_LE(fused.lower(), std::fma(a, b, c));
        EXPECT_GE(fused.upper(), std::fma(a, b, c));
    }

    TEST(enclosure, constants_are_invariant)
    {
        const enclosure x = enclosure::varying(0.2, 0.3);
        EXPECT_FALSE(x.is_invariant());
        EXPECT_FALSE(x.is_constant());
        EXPECT_FALSE((x * 0.).is_invariant());
        EXPECT_TRUE((x * 0.).is_constant());
        const enclosure product = enclosure(0.1) * enclosure(3.);
        EXPECT_TRUE(product.is_invariant());
        EXPECT_TRUE(product.is_constant());
        EXPECT_FALSE((product + x).is_constant());
    }

    TEST(enclosure, comparisons_follow_kleene_logic)
    {
        const enclosure x = enclosure::varying(0.2, 0.3);
        EXPECT_TRUE((x < 0.5).is_decided());
        EXPECT_FALSE((x < 0.25).is_decided());
        EXPECT_FALSE((x == 0.25).is_decided());
        EXPECT_TRUE((x == 0.5).is_decided());
        EXPECT_TRUE((enclosure(0.5) == 0.5).is_decided());
        // false && undecided is false, true || undecided is true.
        EXPECT_TRUE((x > 0.5 && x < 0.25).is_decided());
        EXPECT_TRUE((x < 0.5 || x < 0.25).is_decided());
        EXPECT_FALSE((x < 0.5 && x < 0.25).is_decided());
        EXPECT_FALSE((!(x < 0.25)).is_decided());

        detail::enclosure_undecided = false;
        EXPECT_FALSE(static_cast<bool>(x > 0.5));
        EXPECT_FALSE(detail::enclosure_undecided);
        static_cast<void>(static_cast<bool>(x < 0.25));
        EXPECT_TRUE(detail::enclosure_undecided);
    }

    TEST(enclosure, tanh_saturates)
    {
        const enclosure far = tanh(enclosure::varying(22., 1e3));
        EXPECT_EQ(far.lower(), 1.);
        EXPECT_EQ(far.upper(), 1.);
        EXPECT_TRUE(far.is_constant());
        const enclosure near = tanh(enclosure::varying(1., 2.));
        EXPECT_FALSE(near.is_constant());
        EXPECT_LE(near.lower(), std::tanh(1.));
        EXPECT_GE(near.upper(), std::tanh(2.));
    }

    TEST(enclosure, division_by_an_enclosure_of_zero)
    {
        const enclosure q = enclosure(1.) / enclosure::varying(-1., 1.);
        EXPECT_EQ(q.lower(), -std::numeric_limits<double>::infinity());
        EXPECT_EQ(q.upper(), std::numeric_limits<double>::infinity());
    }

    TEST(enclosure, evaluations_on_boxes_are_sound)
    {
        check_soundness(
            [](const auto& x)
            {
                return disc(x);
            },
            20000);
        check_soundness(
            [](const auto& x)
            {
                return rectangle(x);
            },
            20000);
        check_soundness(
            [](const auto& x)
            {
                return riemann(x);
            },
            20000);
        check_soundness(
            [](const auto& x)
            {
                return front(x);
            },
            20000);
        check_soundness(
            [](const auto& x)
            {
                return stripes(x);
            },
            20000);
    }

    // Boxes a few doubles wide across an interface: every double of the box is evaluated.
    TEST(enclosure, boxes_across_an_interface)
    {
        auto step = [](const auto& x)
        {
            return x[0] < 0.25 + x[1] ? -1.5 : 3.25;
        };
        const double y = 0.125;
        for (int offset = -3; offset <= 3; ++offset)
        {
            double lower = 0.375;
            for (int k = 0; k < offset + 3; ++k)
            {
                lower = std::nextafter(lower, 1.);
            }
            for (int k = 0; k < 3; ++k)
            {
                lower = std::nextafter(lower, 0.);
            }
            for (int width = 0; width < 4; ++width)
            {
                double upper = lower;
                for (int k = 0; k < width; ++k)
                {
                    upper = std::nextafter(upper, 1.);
                }
                const auto [value, valid] = on_box(step, {lower, y}, {upper, y});
                if (!(valid && value.is_constant()))
                {
                    continue;
                }
                for (double x = lower; x <= upper; x = std::nextafter(x, 1.))
                {
                    EXPECT_EQ(step(point{
                                  {x, y}
                    }),
                              step(point{{lower, y}}));
                }
            }
        }
    }
}
