// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <array>
#include <map>
#include <random>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/algorithm.hpp>
#include <samurai/cell_array.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/mpi/level_bounding_boxes.hpp>

namespace samurai
{
    namespace
    {
        using ca_t  = CellArray<2>;
        using lca_t = ca_t::lca_type;

        // A block of cells [x0, x1) x [y0, y1) at the level
        ca_t block(std::size_t level, int x0, int x1, int y0, int y1)
        {
            CellList<2> cl;
            for (int y = y0; y < y1; ++y)
            {
                cl[level][{y}].add_interval({x0, x1});
            }
            return ca_t{cl};
        }
    }

    TEST(level_bounding_boxes, box_of_each_level)
    {
        CellList<2> cl;
        cl[3][{2}].add_interval({1, 4});
        cl[3][{5}].add_interval({0, 2});
        cl[4][{9}].add_interval({7, 8});
        const ca_t pyramid{cl};

        const auto boxes = level_bounding_boxes(pyramid);
        ASSERT_EQ(boxes.size(), ca_t::max_size + 1);
        EXPECT_FALSE(boxes[3].empty());
        EXPECT_EQ(boxes[3].lo[0], 0);
        EXPECT_EQ(boxes[3].hi[0], 4);
        EXPECT_EQ(boxes[3].lo[1], 2);
        EXPECT_EQ(boxes[3].hi[1], 6);
        EXPECT_FALSE(boxes[4].empty());
        EXPECT_EQ(boxes[4].lo[0], 7);
        EXPECT_EQ(boxes[4].hi[1], 10);
        EXPECT_TRUE(boxes[2].empty());
        EXPECT_TRUE(boxes[5].empty());
    }

    TEST(level_bounding_boxes, near_is_symmetric_and_needs_cells)
    {
        const auto a = level_bounding_boxes(block(4, 0, 10, 0, 10));
        const auto b = level_bounding_boxes(block(4, 14, 20, 0, 10));

        // 4 cells apart in x
        EXPECT_TRUE(are_near<2>(a, b, 4, 5));
        EXPECT_TRUE(are_near<2>(b, a, 4, 5));
        EXPECT_FALSE(are_near<2>(a, b, 4, 4));
        EXPECT_FALSE(are_near<2>(b, a, 4, 4));

        // nothing at level 3: never near
        EXPECT_FALSE(are_near<2>(a, b, 3, 1000));

        // the gap is the largest one over the directions
        const auto c = level_bounding_boxes(block(4, 0, 10, 20, 30));
        EXPECT_TRUE(are_near<2>(a, c, 4, 11));
        EXPECT_FALSE(are_near<2>(a, c, 4, 10));
    }

    namespace
    {
        // Whether the box a, translated by (dx, dy), is near b
        bool near(const LevelBoundingBox& a, int dx, int dy, const LevelBoundingBox& b, long long margin)
        {
            return detail::translated_box_is_near<2>(a, std::array<int, 2>{dx, dy}, b, margin);
        }
    }

    // A box `margin` cells away is not near, one `margin - 1` cells away is, on both sides.
    TEST(level_bounding_boxes, translated_box_near_up_to_the_margin)
    {
        const auto a = detail::bounding_box(block(4, 0, 10, 0, 10)[4]);
        const auto b = detail::bounding_box(block(4, 100, 110, 0, 10)[4]);

        // a on the left of b, translated to [85, 95): 5 cells apart
        EXPECT_FALSE(near(a, 85, 0, b, 5));
        EXPECT_TRUE(near(a, 86, 0, b, 5));
        // a on the right of b, translated to [115, 125): 5 cells apart
        EXPECT_FALSE(near(a, 115, 0, b, 5));
        EXPECT_TRUE(near(a, 114, 0, b, 5));

        // the same with b translated towards a, by negative shifts
        EXPECT_FALSE(near(b, -85, 0, a, 5));
        EXPECT_TRUE(near(b, -86, 0, a, 5));
        EXPECT_FALSE(near(b, -115, 0, a, 5));
        EXPECT_TRUE(near(b, -114, 0, a, 5));
    }

    // Boxes that touch share no cell: they are not near with a margin of 0.
    TEST(level_bounding_boxes, translated_box_without_margin)
    {
        const auto a = detail::bounding_box(block(4, 0, 10, 0, 10)[4]);
        EXPECT_TRUE(near(a, 0, 0, a, 0));
        EXPECT_TRUE(near(a, 9, 0, a, 0));
        EXPECT_FALSE(near(a, 10, 0, a, 0));
        EXPECT_TRUE(near(a, 10, 0, a, 1));
        EXPECT_TRUE(near(a, 0, -9, a, 0));
        EXPECT_FALSE(near(a, 0, -10, a, 0));
        EXPECT_TRUE(near(a, 0, -10, a, 1));
    }

    // Through a corner, the boxes must be near along every direction.
    TEST(level_bounding_boxes, translated_box_near_along_every_direction)
    {
        const auto a = detail::bounding_box(block(4, 0, 10, 0, 10)[4]);
        EXPECT_TRUE(near(a, 12, 12, a, 3));
        EXPECT_FALSE(near(a, 13, 12, a, 3));
        EXPECT_FALSE(near(a, 12, 13, a, 3));
        EXPECT_FALSE(near(a, 13, 13, a, 3));
        EXPECT_TRUE(near(a, -12, 12, a, 3));
        EXPECT_FALSE(near(a, -12, 13, a, 3));
    }

    TEST(level_bounding_boxes, translated_empty_box_is_never_near)
    {
        const auto a = detail::bounding_box(block(4, 0, 10, 0, 10)[4]);
        const LevelBoundingBox empty;
        EXPECT_FALSE(near(a, 0, 0, empty, 1000));
        EXPECT_FALSE(near(empty, 0, 0, a, 1000));
        EXPECT_FALSE(near(empty, 0, 0, empty, 1000));
        // the level of a cell array without cells has an empty box
        EXPECT_TRUE(detail::bounding_box(block(4, 0, 10, 0, 10)[3]).empty());
    }

    TEST(level_bounding_boxes, clip_keeps_what_is_within_the_margin)
    {
        const auto cells = block(4, 0, 20, 0, 20);
        const auto box   = level_bounding_boxes(block(4, 8, 12, 8, 12))[4];

        const lca_t clipped = clip(cells[4], box, 2);

        // [6, 14) x [6, 14)
        EXPECT_EQ(clipped.nb_cells(), 64U);
        EXPECT_EQ(clipped.level(), 4U);
        const auto lo = clipped.min_indices();
        const auto hi = clipped.max_indices();
        EXPECT_EQ(lo[0], 6);
        EXPECT_EQ(hi[0], 14);
        EXPECT_EQ(lo[1], 6);
        EXPECT_EQ(hi[1], 14);
    }

    TEST(level_bounding_boxes, clip_keeps_the_storage_index_of_the_intervals)
    {
        auto cells = block(4, 0, 20, 0, 3);
        cells.update_index();
        const auto box = level_bounding_boxes(block(4, 8, 12, 0, 3))[4];

        const lca_t clipped = clip(cells[4], box, 1);

        // each row is cut to [7, 13) but keeps the index of the interval it comes from, so that
        // index + x still locates the cell in the storage of the whole array
        std::size_t rows = 0;
        for_each_interval(clipped,
                          [&](std::size_t, const auto& interval, const auto& index)
                          {
                              const auto& source = cells[4].get_interval(interval, index);
                              EXPECT_EQ(interval.start, 7);
                              EXPECT_EQ(interval.end, 13);
                              EXPECT_EQ(interval.index, source.index);
                              ++rows;
                          });
        EXPECT_EQ(rows, 3U);
    }

    namespace
    {
        // The periods of a domain of `extent` cells of level 4 in x, periodic in x only
        LevelPeriods periodic_in_x(long long extent)
        {
            LevelPeriods periods(ca_t::max_size + 1);
            periods[4] = {extent, 0, 0};
            return periods;
        }

        // The intervals of each row of a level cell array: y -> [(start, end), ...]
        std::map<int, std::vector<std::pair<int, int>>> rows_of(const lca_t& lca)
        {
            std::map<int, std::vector<std::pair<int, int>>> rows;
            for_each_interval(lca,
                              [&](std::size_t, const auto& interval, const auto& index)
                              {
                                  rows[index[0]].emplace_back(interval.start, interval.end);
                              });
            return rows;
        }
    }

    // Two subdomains on both sides of a periodic domain are near through the wrap, in both orders, in
    // the periodic directions only.
    TEST(level_bounding_boxes, near_through_a_periodic_direction)
    {
        const auto a       = level_bounding_boxes(block(4, 0, 4, 0, 10));
        const auto b       = level_bounding_boxes(block(4, 28, 32, 0, 10));
        const auto periods = periodic_in_x(32);

        // 24 cells apart directly, touching through the wrap
        EXPECT_FALSE(are_near<2>(a, b, 4, 5));
        EXPECT_TRUE(are_near<2>(a, b, 4, 1, periods));
        EXPECT_TRUE(are_near<2>(b, a, 4, 1, periods));

        // 4 cells apart through the wrap
        const auto c = level_bounding_boxes(block(4, 24, 28, 0, 10));
        EXPECT_TRUE(are_near<2>(a, c, 4, 5, periods));
        EXPECT_TRUE(are_near<2>(c, a, 4, 5, periods));
        EXPECT_FALSE(are_near<2>(a, c, 4, 4, periods));
        EXPECT_FALSE(are_near<2>(c, a, 4, 4, periods));

        // y is not periodic: far in y stays far
        const auto d = level_bounding_boxes(block(4, 28, 32, 20, 30));
        EXPECT_FALSE(are_near<2>(a, d, 4, 10, periods));
        EXPECT_FALSE(are_near<2>(d, a, 4, 10, periods));
    }

    // Each periodic direction is wrapped on its own: a box near another through the wrap in x and
    // through the wrap in y is near through the corner.
    TEST(level_bounding_boxes, near_through_a_periodic_corner)
    {
        const auto a = level_bounding_boxes(block(4, 0, 4, 0, 4));
        const auto b = level_bounding_boxes(block(4, 28, 32, 28, 32));
        LevelPeriods periods(ca_t::max_size + 1);
        periods[4] = {32, 32, 0};
        EXPECT_FALSE(are_near<2>(a, b, 4, 1, periodic_in_x(32)));
        EXPECT_TRUE(are_near<2>(a, b, 4, 1, periods));
        EXPECT_TRUE(are_near<2>(b, a, 4, 1, periods));
    }

    // A cell near the box directly and one near its image through the wrap are both kept, each in
    // its own place, with the storage index of the interval it comes from.
    TEST(level_bounding_boxes, clip_keeps_what_is_near_a_periodic_image)
    {
        auto cells = block(4, 0, 32, 0, 3);
        cells.update_index();
        const auto box = level_bounding_boxes(block(4, 0, 4, 0, 3))[4];

        const lca_t clipped = clip(cells[4], box, 2, {32, 0, 0});

        // [0, 6) near the box, [30, 32) near its image [32, 36)
        const std::vector<std::pair<int, int>> expected{
            {0,  6 },
            {30, 32}
        };
        for (const auto& [y, intervals] : rows_of(clipped))
        {
            EXPECT_EQ(intervals, expected) << "row " << y;
        }
        EXPECT_EQ(clipped.nb_cells(), 3U * 8U);
        for_each_interval(clipped,
                          [&](std::size_t, const auto& interval, const auto& index)
                          {
                              EXPECT_EQ(interval.index, cells[4].get_interval(interval, index).index);
                          });

        // the same along y: the rows near the box and near its image
        auto columns             = block(4, 0, 3, 0, 32);
        const auto row_box       = level_bounding_boxes(block(4, 0, 3, 0, 4))[4];
        const lca_t clipped_rows = clip(columns[4], row_box, 2, {0, 32, 0});
        std::vector<int> rows;
        for (const auto& [y, intervals] : rows_of(clipped_rows))
        {
            rows.push_back(y);
        }
        EXPECT_EQ(rows, (std::vector<int>{0, 1, 2, 3, 4, 5, 30, 31}));
    }

    // When the margin is wider than the period, the box and its images overlap: every cell is kept
    // once.
    TEST(level_bounding_boxes, clip_keeps_a_cell_once_when_the_images_overlap)
    {
        auto cells = block(4, 0, 8, 0, 2);
        cells.update_index();
        const auto box = level_bounding_boxes(block(4, 0, 4, 0, 2))[4];

        const lca_t clipped = clip(cells[4], box, 4, {8, 0, 0});

        EXPECT_EQ(clipped.nb_cells(), cells[4].nb_cells());
        const std::vector<std::pair<int, int>> whole{
            {0, 8}
        };
        for (const auto& [y, intervals] : rows_of(clipped))
        {
            EXPECT_EQ(intervals, whole) << "row " << y;
        }
    }

    TEST(level_bounding_boxes, clip_to_an_empty_box_is_empty)
    {
        const auto cells = block(4, 0, 20, 0, 20);
        EXPECT_TRUE(clip(cells[4], LevelBoundingBox{}, 100).empty());
    }

    namespace
    {
        // Whether the position x is less than `margin` cells away from [lo, hi), or from one of its
        // translates by -period and +period when period > 0.
        bool within_margin(long long x, long long lo, long long hi, long long margin, long long period)
        {
            for (const long long shift : {-period, 0LL, period})
            {
                if ((shift == 0 || period > 0) && lo - margin + shift <= x && x < hi + margin + shift)
                {
                    return true;
                }
            }
            return false;
        }

        // clip() as its definition reads: every interval of the array is visited, its row is tested
        // and the cells kept along x are found one by one.
        template <std::size_t dim>
        LevelCellArray<dim> clip_every_interval(const LevelCellArray<dim>& lca,
                                                const LevelBoundingBox& box,
                                                long long margin,
                                                const std::array<long long, 3>& period)
        {
            using interval_t = typename LevelCellArray<dim>::interval_t;
            using value_t    = typename interval_t::value_t;
            LevelCellArray<dim> clipped(lca.level(), lca.origin_point(), lca.scaling_factor());
            if (box.empty())
            {
                return clipped;
            }
            std::vector<typename interval_t::index_t> indices;
            for_each_interval(lca,
                              [&](std::size_t, const auto& interval, const auto& index)
                              {
                                  for (std::size_t d = 1; d < dim; ++d)
                                  {
                                      if (!within_margin(index[d - 1], box.lo[d], box.hi[d], margin, period[d]))
                                      {
                                          return;
                                      }
                                  }
                                  long long start = interval.start;
                                  while (start < interval.end)
                                  {
                                      if (!within_margin(start, box.lo[0], box.hi[0], margin, period[0]))
                                      {
                                          ++start;
                                          continue;
                                      }
                                      long long end = start + 1;
                                      while (end < interval.end && within_margin(end, box.lo[0], box.hi[0], margin, period[0]))
                                      {
                                          ++end;
                                      }
                                      clipped.add_interval_back(interval_t{static_cast<value_t>(start), static_cast<value_t>(end)}, index);
                                      indices.push_back(interval.index);
                                      start = end;
                                  }
                              });
            for (std::size_t k = 0; k < indices.size(); ++k)
            {
                clipped[0][k].index = indices[k];
            }
            return clipped;
        }

        // Random level cell arrays, boxes, margins and periods: clip() gives the cells, in the same
        // order, the storage indices and the offsets of the clip that visits every interval.
        template <std::size_t dim>
        void check_clip_against_every_interval(std::size_t cases, std::uint64_t seed)
        {
            using array_t = LevelCellArray<dim>;
            std::mt19937_64 gen(seed);
            const auto uniform = [&](int lo, int hi)
            {
                return std::uniform_int_distribution<int>(lo, hi)(gen);
            };
            const auto draw = [&]()
            {
                return std::uniform_real_distribution<double>(0., 1.)(gen);
            };
            std::size_t non_empty = 0;
            for (std::size_t c = 0; c < cases; ++c)
            {
                // cells in [-n, n)^dim, in rows that leave holes along every direction
                const int n            = uniform(4, dim == 3 ? 12 : 40);
                const double density   = 0.05 + (0.85 * draw());
                const std::size_t side = static_cast<std::size_t>(2 * n);
                const std::size_t rows = dim == 1 ? 1 : (dim == 2 ? side : side * side);
                LevelCellList<dim> lcl(5);
                for (std::size_t row = 0; row < rows; ++row)
                {
                    if (dim > 1 && draw() > density + 0.2)
                    {
                        continue;
                    }
                    xt::xtensor_fixed<int, xt::xshape<dim - 1>> yz;
                    if constexpr (dim > 1)
                    {
                        yz[0] = static_cast<int>(row % side) - n;
                    }
                    if constexpr (dim > 2)
                    {
                        yz[1] = static_cast<int>(row / side) - n;
                    }
                    for (int x = -n; x < n;)
                    {
                        const int length = uniform(1, 6);
                        if (draw() < density)
                        {
                            lcl[yz].add_interval({x, std::min(x + length, n)});
                        }
                        x += length + uniform(0, 3);
                    }
                }
                array_t lca(lcl);
                // storage indices as a mesh sets them, so that a wrong one is seen
                long long storage = 0;
                for (auto& interval : lca[0])
                {
                    interval.index = static_cast<typename array_t::interval_t::index_t>(storage - interval.start);
                    storage += interval.end - interval.start;
                }
                LevelBoundingBox box;
                std::array<long long, 3> period{0, 0, 0};
                for (std::size_t d = 0; d < dim; ++d)
                {
                    box.lo[d] = uniform(-n - 3, n);
                    box.hi[d] = box.lo[d] + uniform(1, n);
                    if (uniform(0, 2) == 0)
                    {
                        period[d] = uniform(1, 3 * n);
                    }
                }
                if (uniform(0, 30) == 0)
                {
                    box = {};
                }
                const long long margin = uniform(0, 8);

                const array_t expected = clip_every_interval(lca, box, margin, period);
                const array_t clipped  = clip(lca, box, margin, period);

                ASSERT_EQ(clipped, expected) << "case " << c;
                // operator== compares the bounds and the offsets, not the storage indices
                for (std::size_t d = 0; d < dim; ++d)
                {
                    for (std::size_t k = 0; k < expected[d].size(); ++k)
                    {
                        EXPECT_EQ(clipped[d][k].index, expected[d][k].index) << "case " << c << ", direction " << d << ", interval " << k;
                    }
                }
                non_empty += expected.empty() ? 0U : 1U;
            }
            // the cases are not all trivial
            EXPECT_GT(non_empty, cases / 3);
        }
    }

    TEST(level_bounding_boxes, clip_is_the_clip_of_every_interval_1d)
    {
        check_clip_against_every_interval<1>(1000, 1);
    }

    TEST(level_bounding_boxes, clip_is_the_clip_of_every_interval_2d)
    {
        check_clip_against_every_interval<2>(1000, 2);
    }

    TEST(level_bounding_boxes, clip_is_the_clip_of_every_interval_3d)
    {
        check_clip_against_every_interval<3>(250, 3);
    }
}
