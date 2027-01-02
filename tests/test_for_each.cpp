// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <gtest/gtest.h>
#include <samurai/amr/mesh.hpp>
#include <samurai/interface.hpp>
#include <samurai/mr/mesh.hpp>

#include "test_common.hpp"

namespace samurai
{
    auto create_meshes(std::size_t level)
    {
        using Config  = mesh_config<1>;
        using Mesh    = decltype(amr::make_empty_mesh(std::declval<Config>()));
        using cl_type = typename Mesh::cl_type;

        cl_type cl1;
        cl1[level][{}].add_interval({-1, 2});
        cl_type cl2;
        cl2[level][{}].add_interval({0, 3});

        auto mesh_cfg = mesh_config<1>().min_level(level).max_level(level).disable_minimal_ghost_width();
        auto m1       = amr::make_mesh(cl1, mesh_cfg);
        auto m2       = amr::make_mesh(cl2, mesh_cfg);
        return std::make_tuple(m1, m2);
    }

    TEST(set, for_each_interval)
    {
        std::size_t level = 1;
        auto meshes       = create_meshes(level);
        auto& m1          = std::get<0>(meshes);
        auto& m2          = std::get<1>(meshes);

        using Mesh      = std::tuple_element_t<0, decltype(meshes)>;
        using mesh_id_t = Mesh::mesh_id_t;

        auto set = intersection(m1[mesh_id_t::cells][level], m2[mesh_id_t::cells][level]);

        int nb_intervals = 0;
        for_each_interval(set,
                          [&](auto l, auto& i, auto&)
                          {
                              nb_intervals++;
                              EXPECT_EQ(l, level);
                              EXPECT_EQ(i.start, 0);
                              EXPECT_EQ(i.end, 2);
                          });
        EXPECT_EQ(nb_intervals, 1);
    }

    TEST(set, for_each_cell)
    {
        std::size_t level = 1;
        auto meshes       = create_meshes(level);
        auto& m1          = std::get<0>(meshes);
        auto& m2          = std::get<1>(meshes);

        using Mesh      = std::tuple_element_t<0, decltype(meshes)>;
        using mesh_id_t = Mesh::mesh_id_t;

        auto set = intersection(m1[mesh_id_t::cells][level], m2[mesh_id_t::cells][level]);

        /** Cell indices in m1:
         *
         *  -2  -1   0   1   2   3
         *   |...|---|---|---|...|
         *     0   1   2   3   4
         *
         * set = [0,2)
         */

        int nb_cells = 0;
        for_each_cell(m1,
                      set,
                      [&](auto& cell)
                      {
                          if (nb_cells == 0)
                          {
                              EXPECT_EQ(cell.center(0), 0.25);
                              EXPECT_EQ(cell.index, 2);
                          }
                          else if (nb_cells == 1)
                          {
                              EXPECT_EQ(cell.center(0), 0.75);
                              EXPECT_EQ(cell.index, 3);
                          }
                          nb_cells++;
                      });
        EXPECT_EQ(nb_cells, 2);
    }

    // A LevelCellArray has no level argument in get_index: for_each_cell used to pass the level
    // anyway, which shifted every cell index.
    TEST(set, for_each_cell_on_level_cell_array)
    {
        constexpr std::size_t dim = 2;
        const std::size_t level   = 3;
        LevelCellArray<dim> lca(level, Box<int, dim>({0, 0}, {8, 8}));
        auto set = self(lca);

        std::size_t nb_cells = 0;
        for_each_cell(lca,
                      set,
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(cell.index, lca.get_index(cell.indices));
                          nb_cells++;
                      });
        EXPECT_EQ(nb_cells, 64u);
    }

    // An empty level cell array has no cell: begin() == end(), and building
    // end() must not step before the start of its empty vectors.
    template <std::size_t dim>
    void expect_no_cell_in_empty_lca()
    {
        const LevelCellArray<dim> lca(3);
        EXPECT_TRUE(lca.begin() == lca.end());
        std::size_t nb_cells = 0;
        for_each_cell(lca,
                      [&](const auto&)
                      {
                          nb_cells++;
                      });
        EXPECT_EQ(nb_cells, 0u);
    }

    TEST(set, for_each_cell_on_empty_level_cell_array)
    {
        expect_no_cell_in_empty_lca<1>();
        expect_no_cell_in_empty_lca<2>();
        expect_no_cell_in_empty_lca<3>();
    }

    // Regression test for #605: the overload taking a direction must be callable without explicit template arguments.
    TEST(for_each_interior_interface, direction_without_template_arguments)
    {
        SKIP_IF_DISTRIBUTED("the interface count is the one of the whole mesh");

        constexpr std::size_t dim = 2;
        Box<double, dim> box({0., 0.}, {1., 1.});
        auto mesh = mra::make_mesh(box, mesh_config<dim>().min_level(3).max_level(3));

        std::size_t nb_x_interfaces = 0;
        for_each_interior_interface(mesh,
                                    DirectionVector<dim>{1, 0},
                                    [&](auto&, auto&)
                                    {
                                        nb_x_interfaces++;
                                    });
        std::size_t nb_y_interfaces = 0;
        for_each_interior_interface(mesh,
                                    DirectionVector<dim>{0, 1},
                                    [&](auto&, auto&)
                                    {
                                        nb_y_interfaces++;
                                    });

        // 8x8 uniform cells: 7 interior interfaces in each of the 8 rows (or columns).
        EXPECT_EQ(nb_x_interfaces, 56u);
        EXPECT_EQ(nb_y_interfaces, 56u);
    }
}
