// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <gtest/gtest.h>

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

    TEST(level_bounding_boxes, clip_to_an_empty_box_is_empty)
    {
        const auto cells = block(4, 0, 20, 0, 20);
        EXPECT_TRUE(clip(cells[4], LevelBoundingBox{}, 100).empty());
    }
}
