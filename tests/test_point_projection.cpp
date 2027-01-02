// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <stdexcept>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/cell_array.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/interval.hpp>
#include <samurai/subset/node.hpp>
#include <samurai/subset/point_projection.hpp>

namespace samurai
{
    namespace
    {
        using interval_t = Interval<int, long long int>;
        using row_t      = std::pair<int, interval_t>;

        template <class Set>
        std::vector<interval_t> collect_1d(const Set& set)
        {
            std::vector<interval_t> out;
            apply(set,
                  [&](const auto& i, const auto&)
                  {
                      out.emplace_back(i.start, i.end);
                  });
            return out;
        }

        template <class Set>
        std::vector<row_t> collect_2d(const Set& set)
        {
            std::vector<row_t> out;
            apply(set,
                  [&](const auto& i, const auto& index)
                  {
                      out.emplace_back(index[0], interval_t(i.start, i.end));
                  });
            return out;
        }
    }

    // Coarsening keeps the fine points that coincide with a coarse point (even
    // indices for one level) and divides their indices: point k at level l is
    // point 2k at level l+1.
    TEST(point_projection, coarsen_1d_keeps_coincident_points)
    {
        CellList<1> cl;
        cl[3][{}].add_interval({0, 5});
        cl[3][{}].add_interval({6, 7});
        cl[3][{}].add_interval({9, 12});
        const CellArray<1> ca(cl);

        // even fine points 0,2,4 | 6 | 10 -> coarse 0,1,2 | 3 | 5
        const auto set = point_projection(ca[3], 2);
        EXPECT_EQ(set.level(), 2);
        EXPECT_EQ(collect_1d(set),
                  (std::vector<interval_t>{
                      {0, 4},
                      {5, 6}
        }));
    }

    TEST(point_projection, coarsen_1d_drops_odd_only_intervals)
    {
        CellList<1> cl;
        cl[3][{}].add_interval({3, 4});
        cl[3][{}].add_interval({7, 8});
        const CellArray<1> ca(cl);

        EXPECT_TRUE(collect_1d(point_projection(ca[3], 2)).empty());
    }

    TEST(point_projection, coarsen_1d_several_levels)
    {
        CellList<1> cl;
        cl[4][{}].add_interval({0, 9});
        const CellArray<1> ca(cl);

        // multiples of 4: 0, 4, 8
        EXPECT_EQ(collect_1d(point_projection(ca[4], 2)),
                  (std::vector<interval_t>{
                      {0, 3}
        }));
    }

    TEST(point_projection, coarsen_1d_negative_indices)
    {
        CellList<1> cl;
        cl[1][{}].add_interval({-3, 2});
        const CellArray<1> ca(cl);

        // even fine points -2, 0 -> coarse -1, 0
        EXPECT_EQ(collect_1d(point_projection(ca[1], 0)),
                  (std::vector<interval_t>{
                      {-1, 1}
        }));
    }

    // Refining returns every fine point whose coarse interpolation corners all
    // belong to the set: in x, [a, b) becomes [a*2^s, (b-1)*2^s + 1).
    TEST(point_projection, refine_1d_hull)
    {
        CellList<1> cl;
        cl[1][{}].add_interval({0, 2});
        cl[1][{}].add_interval({3, 4});
        const CellArray<1> ca(cl);

        EXPECT_EQ(collect_1d(point_projection(ca[1], 2)),
                  (std::vector<interval_t>{
                      {0, 3},
                      {6, 7}
        }));
    }

    TEST(point_projection, refine_1d_several_levels)
    {
        CellList<1> cl;
        cl[0][{}].add_interval({1, 3});
        const CellArray<1> ca(cl);

        EXPECT_EQ(collect_1d(point_projection(ca[0], 2)),
                  (std::vector<interval_t>{
                      {4, 9}
        }));
    }

    TEST(point_projection, coarsen_2d_samples_rows_and_columns)
    {
        CellList<2> cl;
        cl[2][{0}].add_interval({0, 5});
        cl[2][{1}].add_interval({0, 5});
        cl[2][{2}].add_interval({1, 3});
        const CellArray<2> ca(cl);

        // fine row 1 is odd and vanishes; fine row 2 keeps its point x = 2
        EXPECT_EQ(collect_2d(point_projection(ca[2], 1)),
                  (std::vector<row_t>{
                      {0, {0, 3}},
                      {1, {1, 2}}
        }));
    }

    TEST(point_projection, refine_2d_intersects_neighbouring_rows)
    {
        CellList<2> cl;
        cl[0][{0}].add_interval({0, 3});
        cl[0][{1}].add_interval({1, 3});
        const CellArray<2> ca(cl);

        // fine row 1 lies between coarse rows 0 and 1: it only keeps the x
        // range present on both.
        EXPECT_EQ(collect_2d(point_projection(ca[0], 1)),
                  (std::vector<row_t>{
                      {0, {0, 5}},
                      {1, {2, 5}},
                      {2, {2, 5}}
        }));
    }

    TEST(point_projection, refine_2d_gap_between_rows)
    {
        CellList<2> cl;
        cl[0][{0}].add_interval({0, 2});
        cl[0][{2}].add_interval({0, 2});
        const CellArray<2> ca(cl);

        // coarse row 1 is missing: fine rows 1, 2, 3 have no complete corners
        EXPECT_EQ(collect_2d(point_projection(ca[0], 1)),
                  (std::vector<row_t>{
                      {0, {0, 3}},
                      {4, {0, 3}}
        }));
    }

    TEST(point_projection, refine_3d_needs_all_four_coarse_rows)
    {
        // coarse rows (y, z) in {0, 1}^2 all hold x in [0, 2), except (1, 1)
        // which only holds x = 1.
        CellList<3> cl;
        cl[0][{0, 0}].add_interval({0, 2});
        cl[0][{1, 0}].add_interval({0, 2});
        cl[0][{0, 1}].add_interval({0, 2});
        cl[0][{1, 1}].add_interval({1, 2});
        const CellArray<3> ca(cl);

        std::vector<interval_t> centre_row;
        apply(point_projection(ca[0], 1),
              [&](const auto& i, const auto& index)
              {
                  if (index[0] == 1 && index[1] == 1)
                  {
                      centre_row.emplace_back(i.start, i.end);
                  }
              });
        // fine row (y, z) = (1, 1) lies between the four coarse rows: only the
        // fine point x = 2 has all its coarse corners.
        EXPECT_EQ(centre_row,
                  (std::vector<interval_t>{
                      {2, 3}
        }));
    }

    TEST(point_projection, expansion_reads_several_rows_at_once)
    {
        // Expansion traverses the neighbouring rows of a point projection at
        // the same time: each traverser must keep its own intervals.
        CellList<2> cl;
        cl[0][{0}].add_interval({0, 3});
        cl[0][{1}].add_interval({1, 2});
        const CellArray<2> ca(cl);

        // refined: row 0 -> [0, 5), row 1 -> [2, 3), row 2 -> [2, 3)
        EXPECT_EQ(collect_2d(expand(point_projection(ca[0], 1), 1)),
                  (std::vector<row_t>{
                      {-1, {-1, 6}},
                      {0,  {-1, 6}},
                      {1,  {-1, 6}},
                      {2,  {1, 4} },
                      {3,  {1, 4} }
        }));
    }

    TEST(point_projection, point_sets_of_different_levels_do_not_mix)
    {
        // An n-ary operation brings its operands to the finest level with the
        // cell-centred rule, which is wrong for points: it must refuse to
        // combine a point set with a set of another level.
        CellList<1> cl;
        cl[2][{}].add_interval({0, 9});
        cl[1][{}].add_interval({0, 3});
        const CellArray<1> ca(cl);

        EXPECT_THROW(intersection(point_projection(ca[2], 2), ca[1]), std::logic_error);
        EXPECT_THROW(union_(ca[1], expand(point_projection(ca[2], 2), 1)), std::logic_error);
        EXPECT_NO_THROW(intersection(point_projection(ca[2], 1), ca[1]));
        // cell-centred sets keep their implicit level change
        EXPECT_NO_THROW(intersection(ca[2], ca[1]));
        static_assert(is_point_set_v<decltype(translate(point_projection(ca[2], 1), xt::xtensor_fixed<int, xt::xshape<1>>{1}))>);
        static_assert(!is_point_set_v<decltype(intersection(ca[2], ca[1]))>);
    }

    TEST(point_projection, coarsen_after_refine_is_identity)
    {
        CellList<2> cl;
        cl[1][{-1}].add_interval({-2, 1});
        cl[1][{0}].add_interval({-1, 4});
        cl[1][{0}].add_interval({6, 7});
        cl[1][{3}].add_interval({2, 5});
        const CellArray<2> ca(cl);

        const auto expected = collect_2d(self(ca[1]));
        EXPECT_EQ(collect_2d(point_projection(point_projection(ca[1], 3), 1)), expected);
    }

    TEST(point_projection, same_level_is_identity)
    {
        CellList<2> cl;
        cl[2][{0}].add_interval({1, 4});
        cl[2][{3}].add_interval({0, 2});
        const CellArray<2> ca(cl);

        EXPECT_EQ(collect_2d(point_projection(ca[2], 2)), collect_2d(self(ca[2])));
    }

    TEST(point_projection, composes_with_set_expressions)
    {
        CellList<1> cl;
        cl[2][{}].add_interval({0, 9});
        cl[1][{}].add_interval({1, 3});
        const CellArray<1> ca(cl);

        // fine points 0..8 at level 2 -> coarse 0..4 at level 1, minus [1, 3)
        const auto set = difference(point_projection(ca[2], 1), ca[1]);
        EXPECT_EQ(collect_1d(set),
                  (std::vector<interval_t>{
                      {0, 1},
                      {3, 5}
        }));
    }
}
