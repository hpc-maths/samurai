// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <samurai/box.hpp>
#include <samurai/cell_array.hpp>
#include <samurai/cell_list.hpp>
#include <samurai/field.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>

namespace samurai::fd
{
    namespace
    {
        using interval_t = default_config::interval_t;

        template <class LCA>
        std::vector<interval_t> intervals_1d(const LCA& lca)
        {
            std::vector<interval_t> out;
            for_each_interval(lca,
                              [&](std::size_t, const auto& i, const auto&)
                              {
                                  out.emplace_back(i.start, i.end);
                              });
            return out;
        }

        using Config1d = PointMeshConfig<1, 2, 1>;
        using Mesh1d   = PointMesh<Config1d>;
        using id_t     = PointMeshId;

        const Box<double, 1> unit_1d({0.}, {1.});

        // Builds a 1D mesh from the given real points and checks that the
        // constructor rejects it for the expected reason.
        void expect_rejected(const CellList<1>& real, std::size_t min_level, std::size_t max_level, const std::string& reason)
        {
            try
            {
                const Mesh1d mesh(unit_1d, min_level, max_level, CellArray<1>(real));
                ADD_FAILURE() << "mesh accepted, expected: " << reason;
            }
            catch (const std::runtime_error& e)
            {
                EXPECT_NE(std::string(e.what()).find(reason), std::string::npos) << e.what();
            }
        }
    }

    // The coarsest level needs at least prediction_order points per
    // direction: with s = 2 (4 points) on [0, 1], levels start at 2 (5 points).

    TEST(point_mesh, uniform_holds_every_point_of_the_domain)
    {
        const Mesh1d mesh(unit_1d, 2, 4);

        // [0, 1] at level 4 has 2^4 + 1 points
        EXPECT_EQ(intervals_1d(mesh[id_t::cells][4]),
                  (std::vector<interval_t>{
                      {0, 17}
        }));
        EXPECT_TRUE(mesh[id_t::cells][3].empty());
        EXPECT_TRUE(mesh[id_t::cells][2].empty());
    }

    TEST(point_mesh, injected_copies_form_the_pyramid)
    {
        const Mesh1d mesh(unit_1d, 2, 4);

        EXPECT_TRUE(mesh[id_t::injected][4].empty());
        EXPECT_EQ(intervals_1d(mesh[id_t::injected][3]),
                  (std::vector<interval_t>{
                      {0, 9}
        }));
        EXPECT_EQ(intervals_1d(mesh[id_t::injected][2]),
                  (std::vector<interval_t>{
                      {0, 5}
        }));
        for (std::size_t level = 2; level <= 4; ++level)
        {
            EXPECT_TRUE(mesh[id_t::predicted][level].empty());
        }
        EXPECT_EQ(mesh.nb_cells(id_t::reference), 17u + 9u + 5u);
    }

    TEST(point_mesh, point_coordinates)
    {
        const Mesh1d mesh(unit_1d, 2, 4);

        std::vector<double> x;
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          x.push_back(cell.corner(0));
                      });
        ASSERT_EQ(x.size(), 17u);
        EXPECT_DOUBLE_EQ(x.front(), 0.);
        EXPECT_DOUBLE_EQ(x[3], 3. / 16);
        EXPECT_DOUBLE_EQ(x.back(), 1.);
    }

    TEST(point_mesh, uniform_2d_domain)
    {
        using Mesh2d = PointMesh<PointMeshConfig<2, 2, 1>>;
        const Box<double, 2> box({0., 0.}, {1., 0.5});
        const Mesh2d mesh(box, 3, 4);

        // [0, 1] x [0, 0.5] at level 4: 17 x 9 points, at level 3: 9 x 5
        EXPECT_EQ(mesh.nb_cells(4, id_t::cells), 153u);
        EXPECT_EQ(mesh.nb_cells(3, id_t::injected), 45u);
    }

    TEST(point_mesh, adaptive_mesh_predicts_the_missing_stencil_neighbours)
    {
        // level 4 resolves [0, 1/2], level 3 the rest of [0, 1]
        CellList<1> real;
        real[4][{}].add_interval({0, 9});
        real[3][{}].add_interval({5, 9});
        const Mesh1d mesh(unit_1d, 2, 4, CellArray<1>(real));

        EXPECT_EQ(intervals_1d(mesh[id_t::injected][3]),
                  (std::vector<interval_t>{
                      {0, 5}
        }));
        EXPECT_EQ(intervals_1d(mesh[id_t::injected][2]),
                  (std::vector<interval_t>{
                      {0, 5}
        }));
        // the right neighbour of the last real point of level 4 is predicted
        EXPECT_EQ(intervals_1d(mesh[id_t::predicted][4]),
                  (std::vector<interval_t>{
                      {9, 10}
        }));
        EXPECT_TRUE(mesh[id_t::predicted][3].empty());
        EXPECT_EQ(intervals_1d(mesh[id_t::reference][4]),
                  (std::vector<interval_t>{
                      {0, 10}
        }));
    }

    TEST(point_mesh, rejects_a_point_real_on_two_levels)
    {
        CellList<1> real;
        real[4][{}].add_interval({0, 17});
        real[3][{}].add_interval({0, 1}); // also point 0 of level 4
        expect_rejected(real, 2, 4, "points real on two levels");
    }

    TEST(point_mesh, rejects_an_uncovered_coarsest_level)
    {
        // a single level whose last domain point (x = 1) is missing
        CellList<1> real;
        real[2][{}].add_interval({0, 4});
        expect_rejected(real, 2, 2, "domain points that are not known");
    }

    TEST(point_mesh, rejects_a_prediction_support_that_is_not_known)
    {
        // a lone odd point at level 4 and nothing known at level 3: its
        // predicted neighbours need level-3 points.
        CellList<1> real;
        real[4][{}].add_interval({9, 10});
        real[2][{}].add_interval({0, 5});
        expect_rejected(real, 2, 4, "predicted points whose prediction support is not known at level 4");
    }

    TEST(point_mesh, rejects_a_point_outside_the_domain)
    {
        CellList<1> real;
        real[2][{}].add_interval({0, 6});
        expect_rejected(real, 2, 2, "real points outside the domain");
    }

    TEST(point_mesh, scalar_field_lives_on_the_reference_points)
    {
        CellList<1> real;
        real[4][{}].add_interval({0, 9});
        real[3][{}].add_interval({5, 9});
        Mesh1d mesh(unit_1d, 2, 4, CellArray<1>(real));

        auto u = make_scalar_field<double>("u", mesh);
        EXPECT_EQ(u.array().size(), mesh.nb_cells(id_t::reference));

        for_each_cell(mesh[id_t::reference],
                      [&](const auto& cell)
                      {
                          u[cell] = cell.corner(0);
                      });
        // point 4 of level 3 is x = 1/2, an injected copy of point 8 of level 4
        EXPECT_DOUBLE_EQ(u(3, interval_t{4, 5})[0], 0.5);
        EXPECT_DOUBLE_EQ(u(4, interval_t{8, 9})[0], 0.5);
    }

    TEST(point_mesh, every_collection_addresses_the_reference_storage)
    {
        CellList<1> real;
        real[4][{}].add_interval({0, 9});
        real[3][{}].add_interval({5, 9});
        Mesh1d mesh(unit_1d, 2, 4, CellArray<1>(real));
        auto u = make_scalar_field<double>("u", mesh, 0.);

        for (auto id : {id_t::cells, id_t::injected, id_t::predicted})
        {
            for_each_cell(mesh[id],
                          [&](const auto& cell)
                          {
                              u[cell] += 1;
                          });
        }
        // the three collections partition the reference points
        for_each_cell(mesh[id_t::reference],
                      [&](const auto& cell)
                      {
                          EXPECT_EQ(u[cell], 1.) << "level " << cell.level << " index " << cell.indices;
                      });
    }

    TEST(point_mesh, rejects_a_shifted_support_near_the_boundary)
    {
        // With s = 3, the predicted point 3 of level 5 (k = 1) uses the
        // shifted stencil 0..5 of level 4, not the centred one -1..4. Point 5
        // of level 4 is only predicted, so the mesh is invalid.
        using Mesh6 = PointMesh<PointMeshConfig<1, 3, 1>>;
        CellList<1> real;
        real[5][{}].add_interval({0, 3});
        real[4][{}].add_interval({2, 5});
        real[3][{}].add_interval({3, 9});
        try
        {
            const Mesh6 mesh(unit_1d, 3, 5, CellArray<1>(real));
            ADD_FAILURE() << "mesh accepted";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_NE(std::string(e.what()).find("predicted points whose prediction support is not known at level 5"), std::string::npos)
                << e.what();
        }
    }

    TEST(point_mesh, rejects_a_coarsest_level_too_small_for_the_prediction)
    {
        // s = 3 needs 6 coarse points per direction; level 2 has 5
        using Mesh6 = PointMesh<PointMeshConfig<1, 3, 1>>;
        try
        {
            const Mesh6 mesh(unit_1d, 2, 4);
            ADD_FAILURE() << "mesh accepted";
        }
        catch (const std::runtime_error& e)
        {
            EXPECT_NE(std::string(e.what()).find("fewer points than the prediction order"), std::string::npos) << e.what();
        }
    }
}
