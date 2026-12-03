// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// Assignment of a field expression over the whole storage (field/flat_assign.hpp): on the cells it gives the bits of
// the assignment interval by interval, for any number of threads, and an expression that does not qualify goes
// through the cells.

#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#ifdef SAMURAI_WITH_OPENMP
#include <omp.h>
#endif

#include <samurai/field.hpp>
#include <samurai/mr/adapt.hpp>
#include <samurai/mr/mesh.hpp>

#include "entry_table_test_utils.hpp"

namespace samurai
{
    namespace
    {
        // What the assignment did before the flat path: the expression evaluated on each interval of the cells.
        template <class Field, class E>
        void assign_by_intervals(Field& dest, const E& e)
        {
            for_each_interval(dest.mesh(),
                              [&](std::size_t level, const auto& i, const auto& index)
                              {
                                  noalias(dest(level, i, index)) = e(level, i, index);
                              });
        }

        template <class Field>
        void fill_with_pattern(Field& f, double shift)
        {
            f.fill(0.);
            std::size_t k = 0;
            for_each_cell(f.mesh(),
                          [&](const auto& cell)
                          {
                              for (std::size_t c = 0; c < Field::n_comp; ++c)
                              {
                                  field_value(f, cell, c) = shift + std::sin(0.37 * static_cast<double>(k++)) + 0.1 * static_cast<double>(c);
                              }
                          });
        }

        template <class Field>
        bool same_bits_on_cells(const Field& f, const Field& g)
        {
            bool same = true;
            for_each_cell(f.mesh(),
                          [&](const auto& cell)
                          {
                              for (std::size_t c = 0; c < Field::n_comp; ++c)
                              {
                                  const auto x = std::bit_cast<std::uint64_t>(static_cast<double>(field_value(f, cell, c)));
                                  const auto y = std::bit_cast<std::uint64_t>(static_cast<double>(field_value(g, cell, c)));
                                  same         = same && x == y;
                              }
                          });
            return same;
        }

        // The flat path, which SAMURAI_CHECK_NAN turns off to keep the NaN checks of the accesses to the cells.
        template <class Field, class E>
        void assign_flat_checked(Field& dest, const E& e)
        {
            const bool flat = detail::assign_flat(dest, e);
#ifdef SAMURAI_CHECK_NAN
            EXPECT_FALSE(flat);
            dest = e;
#else
            EXPECT_TRUE(flat);
#endif
        }

        // Runs `check(threads)` with 1, 2, 4 and 8 threads.
        template <class F>
        void for_threads(F&& check)
        {
            for (int threads : {1, 2, 4, 8})
            {
#ifdef SAMURAI_WITH_OPENMP
                const int saved = omp_get_max_threads();
                omp_set_num_threads(threads);
#endif
                check(threads);
#ifdef SAMURAI_WITH_OPENMP
                omp_set_num_threads(saved);
#endif
            }
        }
    }

    TEST(flat_assign, scalar_field_matches_the_interval_loop)
    {
        // 2D, level 9: the storage holds more than the 65536 values from which the threads share it
        test::with_adapted_field<2>(
            false,
            [](auto& u)
            {
                auto& mesh = u.mesh();
                ASSERT_GT(mesh.nb_cells(), 65536u);
                auto a = make_scalar_field<double>("a", mesh);
                auto b = make_scalar_field<double>("b", mesh);
                fill_with_pattern(a, 1.);
                fill_with_pattern(b, 2.);
                const double dt = 0.0123;

                auto expected = make_scalar_field<double>("expected", mesh);
                expected.fill(0.);
                assign_by_intervals(expected, a - dt * b * b / (1. + a * a));

                for_threads(
                    [&](int)
                    {
                        auto got = make_scalar_field<double>("got", mesh);
                        got.fill(0.);
                        auto e = a - dt * b * b / (1. + a * a);
                        assign_flat_checked(got, e);
                        EXPECT_TRUE(same_bits_on_cells(got, expected));

                        auto via_operator = make_scalar_field<double>("via_operator", mesh);
                        via_operator.fill(0.);
                        via_operator = a - dt * b * b / (1. + a * a);
                        EXPECT_TRUE(same_bits_on_cells(via_operator, expected));
                        EXPECT_FALSE(via_operator.ghosts_updated());
                    });
            },
            1,
            10);
    }

    TEST(flat_assign, vector_fields_match_the_interval_loop)
    {
        test::with_adapted_field<2>(
            false,
            [](auto& u)
            {
                auto& mesh = u.mesh();
                auto v3a   = make_vector_field<double, 3>("v3a", mesh);
                auto v3b   = make_vector_field<double, 3>("v3b", mesh);
                auto v1a   = make_vector_field<double, 1>("v1a", mesh);
                auto v1b   = make_vector_field<double, 1>("v1b", mesh);
                fill_with_pattern(v3a, 1.);
                fill_with_pattern(v3b, 2.);
                fill_with_pattern(v1a, 1.);
                fill_with_pattern(v1b, 2.);

                auto expected3 = make_vector_field<double, 3>("expected3", mesh);
                auto expected1 = make_vector_field<double, 1>("expected1", mesh);
                expected3.fill(0.);
                expected1.fill(0.);
                assign_by_intervals(expected3, v3a - 0.01 * v3b);
                assign_by_intervals(expected1, v1a - 0.01 * v1b);

                for_threads(
                    [&](int)
                    {
                        auto got3 = make_vector_field<double, 3>("got3", mesh);
                        auto got1 = make_vector_field<double, 1>("got1", mesh);
                        got3.fill(0.);
                        got1.fill(0.);
                        auto e3 = v3a - 0.01 * v3b;
                        auto e1 = v1a - 0.01 * v1b;
                        assign_flat_checked(got3, e3);
                        assign_flat_checked(got1, e1);
                        EXPECT_TRUE(same_bits_on_cells(got3, expected3));
                        EXPECT_TRUE(same_bits_on_cells(got1, expected1));
                    });
            },
            1,
            7);
    }

    TEST(flat_assign, in_place_update)
    {
        test::with_adapted_field<2>(
            false,
            [](auto& u)
            {
                auto& mesh = u.mesh();
                auto a     = make_scalar_field<double>("a", mesh);
                auto b     = make_scalar_field<double>("b", mesh);
                fill_with_pattern(a, 1.);
                fill_with_pattern(b, 2.);
                auto expected = make_scalar_field<double>("expected", mesh);
                expected.fill(0.);
                assign_by_intervals(expected, a - 0.5 * b);
                a = a - 0.5 * b; // the destination is an operand
                EXPECT_TRUE(same_bits_on_cells(a, expected));
            },
            1,
            7);
    }

    TEST(flat_assign, other_mesh_falls_back_to_the_cells)
    {
        test::with_adapted_field<2>(
            false,
            [](auto& u)
            {
                auto& mesh = u.mesh();
                auto copy  = mesh; // same cells, another mesh object
                auto a     = make_scalar_field<double>("a", mesh);
                auto c     = make_scalar_field<double>("c", copy);
                fill_with_pattern(a, 1.);
                fill_with_pattern(c, 2.);

                auto expected = make_scalar_field<double>("expected", mesh);
                expected.fill(0.);
                assign_by_intervals(expected, a + c);

                for_threads(
                    [&](int)
                    {
                        auto got = make_scalar_field<double>("got", mesh);
                        got.fill(0.);
                        auto e = a + c;
                        EXPECT_FALSE(detail::assign_flat(got, e));
                        got = a + c;
                        EXPECT_TRUE(same_bits_on_cells(got, expected));
                    });
            },
            1,
            7);
    }
}
