// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <cmath>
#include <cstddef>

#include <gtest/gtest.h>

#include <samurai/schemes/fd/interpolatory_prediction.hpp>

namespace samurai::fd
{
    namespace
    {
        // p(x) = sum_{j<=degree} (j + 1) x^j, evaluated on the coarse grid
        double polynomial(int degree, double x)
        {
            double value = 0;
            for (int j = 0; j <= degree; ++j)
            {
                value += (j + 1) * std::pow(x, j);
            }
            return value;
        }

        // Value predicted for the odd fine point 2k+1 (coarse position k + 1/2)
        // from the coarse points lo..hi, applied to the polynomial of the given
        // degree.
        template <std::size_t order>
        double predict_polynomial(int degree, int k, int lo, int hi)
        {
            const auto stencil = odd_point_stencil<order>(k, lo, hi);
            double value       = 0;
            for (std::size_t m = 0; m < order; ++m)
            {
                value += stencil.weights[m] * polynomial(degree, stencil.first + static_cast<int>(m));
            }
            return value;
        }

        template <std::size_t order>
        void expect_exact_up_to_degree(int k, int lo, int hi)
        {
            for (int degree = 0; degree < static_cast<int>(order); ++degree)
            {
                EXPECT_NEAR(predict_polynomial<order>(degree, k, lo, hi), polynomial(degree, k + 0.5), 1e-12)
                    << "order " << order << ", degree " << degree << ", k " << k;
            }
        }
    }

    TEST(interpolatory_prediction, interior_weights_match_the_reference_table)
    {
        // beta coefficients of Postel (107): symmetric weights on k-s+1..k+s
        const auto w2 = odd_point_stencil<2>(10, 0, 20).weights;
        EXPECT_DOUBLE_EQ(w2[0], 0.5);
        EXPECT_DOUBLE_EQ(w2[1], 0.5);

        const auto w4 = odd_point_stencil<4>(10, 0, 20).weights;
        EXPECT_DOUBLE_EQ(w4[0], -1. / 16);
        EXPECT_DOUBLE_EQ(w4[1], 9. / 16);
        EXPECT_DOUBLE_EQ(w4[2], 9. / 16);
        EXPECT_DOUBLE_EQ(w4[3], -1. / 16);

        const auto w6 = odd_point_stencil<6>(10, 0, 20).weights;
        EXPECT_DOUBLE_EQ(w6[0], 3. / 256);
        EXPECT_DOUBLE_EQ(w6[1], -25. / 256);
        EXPECT_DOUBLE_EQ(w6[2], 150. / 256);
        EXPECT_DOUBLE_EQ(w6[3], 150. / 256);
        EXPECT_DOUBLE_EQ(w6[4], -25. / 256);
        EXPECT_DOUBLE_EQ(w6[5], 3. / 256);
    }

    TEST(interpolatory_prediction, interior_stencil_is_centred)
    {
        EXPECT_EQ(odd_point_stencil<2>(10, 0, 20).first, 10);
        EXPECT_EQ(odd_point_stencil<4>(10, 0, 20).first, 9);
        EXPECT_EQ(odd_point_stencil<6>(10, 0, 20).first, 8);
    }

    TEST(interpolatory_prediction, exact_for_polynomials_in_the_interior)
    {
        expect_exact_up_to_degree<2>(5, 0, 12);
        expect_exact_up_to_degree<4>(5, 0, 12);
        expect_exact_up_to_degree<6>(5, 0, 12);
    }

    TEST(interpolatory_prediction, stencil_stays_inside_near_the_boundaries)
    {
        // coarse points 0..8 (both boundary points included)
        for (int k = 0; k < 8; ++k)
        {
            const auto stencil = odd_point_stencil<6>(k, 0, 8);
            EXPECT_GE(stencil.first, 0) << "k " << k;
            EXPECT_LE(stencil.first + 5, 8) << "k " << k;
        }
        EXPECT_EQ(odd_point_stencil<4>(0, 0, 8).first, 0);
        EXPECT_EQ(odd_point_stencil<4>(7, 0, 8).first, 5);
    }

    TEST(interpolatory_prediction, exact_for_polynomials_near_the_boundaries)
    {
        for (int k = 0; k < 8; ++k)
        {
            expect_exact_up_to_degree<2>(k, 0, 8);
            expect_exact_up_to_degree<4>(k, 0, 8);
            expect_exact_up_to_degree<6>(k, 0, 8);
        }
    }

    TEST(interpolatory_prediction, negative_coordinates)
    {
        expect_exact_up_to_degree<4>(-3, -6, 2);
        expect_exact_up_to_degree<4>(-6, -6, 2);
    }
}
