// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#include <cmath>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>

#include <gtest/gtest.h>
#include <highfive/H5Easy.hpp>

#include <samurai/box.hpp>
#include <samurai/field.hpp>
#include <samurai/schemes/fd/point_adapt.hpp>
#include <samurai/schemes/fd/point_io.hpp>
#include <samurai/schemes/fd/point_mesh.hpp>
#include <samurai/schemes/fd/point_mr.hpp>

namespace samurai::fd
{
    namespace
    {
        using id_t   = PointMeshId;
        using Mesh2d = PointMesh<PointMeshConfig<2, 2, 1>>;

        // a 2D mesh adapted to a narrow Gaussian: several levels in use
        Mesh2d adapted_mesh()
        {
            Mesh2d mesh(Box<double, 2>({0., 0.}, {1., 1.}), 2, 6);
            auto u = make_scalar_field<double>("u", mesh);
            for_each_cell(mesh[id_t::cells],
                          [&](const auto& cell)
                          {
                              const auto x = cell.corner();
                              u[cell]      = std::exp(-((x[0] - 0.4) * (x[0] - 0.4) + (x[1] - 0.6) * (x[1] - 0.6)) / 0.005);
                          });
            fd::adapt(mesh, u, 1e-3);
            return mesh;
        }
    }

    TEST(point_io, uniform_cover_is_the_finest_grid)
    {
        using Mesh1d = PointMesh<PointMeshConfig<1, 2, 1>>;
        const Mesh1d mesh(Box<double, 1>({0.}, {1.}), 2, 4);
        const auto leaves = cell_cover(mesh);
        EXPECT_EQ(leaves[4].nb_cells(), 16u);
        EXPECT_TRUE(leaves[3].empty());
        EXPECT_TRUE(leaves[2].empty());
    }

    TEST(point_io, cover_partitions_an_adapted_domain)
    {
        const auto mesh     = adapted_mesh();
        const auto leaves   = cell_cover(mesh);
        const std::size_t L = mesh.max_level();

        std::size_t levels_in_use = 0;
        std::size_t area          = 0; // in cells of the finest level
        typename Mesh2d::lca_type covered(L, mesh.origin_point(), mesh.scaling_factor());
        for (std::size_t level = mesh.min_level(); level <= L; ++level)
        {
            levels_in_use += leaves[level].empty() ? 0 : 1;
            area += leaves[level].nb_cells() << (2 * (L - level));
            covered = typename Mesh2d::lca_type(union_(covered, self(leaves[level]).on(L)), mesh.origin_point(), mesh.scaling_factor());
        }
        EXPECT_GE(levels_in_use, 3u);
        // no gap: the leaves cover the 2^L x 2^L cells; no overlap: their areas add up to it
        EXPECT_EQ(covered.nb_cells(), std::size_t{1} << (2 * L));
        EXPECT_EQ(area, std::size_t{1} << (2 * L));
    }

    TEST(point_io, save_cells_writes_every_leaf)
    {
        auto mesh = adapted_mesh();
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh[id_t::reference],
                      [&](const auto& cell)
                      {
                          u[cell] = cell.corner(0) + 2. * cell.corner(1);
                      });

        const auto dir = std::filesystem::temp_directory_path() / "samurai_test_point_io";
        save_cells(dir, "cells", mesh, u);

        std::size_t n_leaves = 0;
        for (const auto& leaves : cell_cover(mesh))
        {
            n_leaves += leaves.nb_cells();
        }
        std::ifstream in(dir / "cells.xdmf");
        std::stringstream content;
        content << in.rdbuf();
        EXPECT_NE(content.str().find(fmt::format(R"(TopologyType="Quadrilateral" NumberOfElements="{}")", n_leaves)), std::string::npos);
        EXPECT_NE(content.str().find(R"(<Attribute Name="u" AttributeType="Scalar" Center="Node">)"), std::string::npos);
        EXPECT_NE(content.str().find("cells.h5:/mesh/connectivity"), std::string::npos);

        // every vertex carries the value of the linear field at its coordinates
        H5Easy::File file((dir / "cells.h5").string(), H5Easy::File::ReadOnly);
        const auto connectivity = H5Easy::load<std::vector<std::vector<std::size_t>>>(file, "/mesh/connectivity");
        const auto points       = H5Easy::load<std::vector<std::vector<double>>>(file, "/mesh/points");
        const auto values       = H5Easy::load<std::vector<double>>(file, "/fields/u");
        EXPECT_EQ(connectivity.size(), n_leaves);
        ASSERT_EQ(values.size(), points.size());
        for (std::size_t k = 0; k < points.size(); ++k)
        {
            EXPECT_NEAR(values[k], points[k][0] + 2. * points[k][1], 1e-12);
        }
        std::filesystem::remove_all(dir);
    }

    TEST(point_io, save_points_writes_the_real_points_in_hdf5)
    {
        auto mesh = adapted_mesh();
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          u[cell] = cell.corner(0) - 3. * cell.corner(1);
                      });

        const auto dir = std::filesystem::temp_directory_path() / "samurai_test_point_io_points";
        save_points(dir, "points", mesh, u);
        ASSERT_TRUE(std::filesystem::exists(dir / "points.xdmf"));

        H5Easy::File file((dir / "points.h5").string(), H5Easy::File::ReadOnly);
        const auto coordinates = H5Easy::load<std::vector<std::vector<double>>>(file, "/points/coordinates");
        const auto levels      = H5Easy::load<std::vector<std::size_t>>(file, "/points/level");
        const auto values      = H5Easy::load<std::vector<double>>(file, "/fields/u");
        ASSERT_EQ(coordinates.size(), mesh.nb_cells(id_t::cells));
        ASSERT_EQ(levels.size(), coordinates.size());
        ASSERT_EQ(values.size(), coordinates.size());
        for (std::size_t k = 0; k < coordinates.size(); ++k)
        {
            EXPECT_EQ(coordinates[k][2], 0.);
            EXPECT_GE(levels[k], mesh.min_level());
            EXPECT_LE(levels[k], mesh.max_level());
            EXPECT_DOUBLE_EQ(values[k], coordinates[k][0] - 3. * coordinates[k][1]);
        }
        std::filesystem::remove_all(dir);
    }

    TEST(point_io, reconstruction_is_exact_on_cubics_at_any_point)
    {
        auto mesh = adapted_mesh();
        auto u    = make_scalar_field<double>("u", mesh);
        for_each_cell(mesh[id_t::cells],
                      [&](const auto& cell)
                      {
                          const auto x = cell.corner();
                          u[cell]      = x[0] * x[0] * x[0] - x[0] * x[1] + 2. * x[1] * x[1];
                      });
        update_ghosts(u);
        reconstruction_cache_t<Mesh2d> cache;
        const std::size_t L = mesh.max_level();
        const double h      = mesh.cell_length(L);
        for (int i = 0; i <= (1 << L); i += 7)
        {
            for (int j = 0; j <= (1 << L); j += 5)
            {
                const double x = h * i;
                const double y = h * j;
                EXPECT_NEAR(reconstructed_value(u, L, point_coords_t<Mesh2d>{i, j}, cache), x * x * x - x * y + 2. * y * y, 1e-12);
            }
        }
    }
}
