// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "../../algorithm.hpp"
#include "../../subset/node.hpp"
#include "point_mesh.hpp"
#include "point_mr.hpp"

namespace samurai::fd
{
    /**
     * @brief Writes the real points of a point-centred mesh as an XDMF point
     * cloud (Polyvertex topology), with the level and the given scalar fields
     * as point attributes.
     *
     * Values are stored inline as XML, so the file needs no HDF5 reader; it
     * suits the mesh sizes of a proof of concept. In ParaView, display it with
     * the "Point Gaussian" representation. The values are point values, not
     * cell averages, so the file deliberately contains no cells.
     */
    template <class Mesh, class... Fields>
    void save_points(const std::filesystem::path& path, const std::string& filename, const Mesh& mesh, const Fields&... fields)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        std::filesystem::create_directories(path);
        std::ofstream out(path / (filename + ".xdmf"));
        if (!out)
        {
            throw std::runtime_error(fmt::format("save_points: cannot open {}", (path / (filename + ".xdmf")).string()));
        }

        const auto& real    = mesh[mesh_id_t::cells];
        const std::size_t n = real.nb_cells();

        std::string coordinates;
        std::string levels;
        coordinates.reserve(n * 3 * 12);
        for_each_cell(real,
                      [&](const auto& cell)
                      {
                          const auto x = cell.corner();
                          for (std::size_t d = 0; d < 3; ++d)
                          {
                              coordinates += fmt::format("{} ", d < Mesh::dim ? x[d] : 0.);
                          }
                          coordinates += "\n";
                          levels += fmt::format("{}\n", cell.level);
                      });

        const auto attribute = [&](const auto& field)
        {
            std::string values;
            for_each_cell(real,
                          [&](const auto& cell)
                          {
                              values += fmt::format("{}\n", field[cell]);
                          });
            return fmt::format(R"(      <Attribute Name="{}" AttributeType="Scalar" Center="Node">
        <DataItem Dimensions="{}" NumberType="Float" Precision="8" Format="XML">
{}        </DataItem>
      </Attribute>
)",
                               field.name(),
                               n,
                               values);
        };

        std::string attributes;
        ((attributes += attribute(fields)), ...);

        out << fmt::format(R"(<?xml version="1.0" ?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="{}" GridType="Uniform">
      <Topology TopologyType="Polyvertex" NumberOfElements="{}" NodesPerElement="1"/>
      <Geometry GeometryType="XYZ">
        <DataItem Dimensions="{} 3" NumberType="Float" Precision="8" Format="XML">
{}        </DataItem>
      </Geometry>
      <Attribute Name="level" AttributeType="Scalar" Center="Node">
        <DataItem Dimensions="{}" NumberType="Int" Format="XML">
{}        </DataItem>
      </Attribute>
{}    </Grid>
  </Domain>
</Xdmf>
)",
                           filename,
                           n,
                           n,
                           coordinates,
                           n,
                           levels,
                           attributes);
    }

    /**
     * @brief Cells that tile the domain of a point-centred mesh, level by
     * level, for visualisation.
     *
     * Here an index names a cell, [k, k+1] at its level, whose 2^dim corners
     * are points of that level. A cell of level l exists when its corners are
     * all stored (known or predicted points). Going down from the coarsest
     * level, which holds the whole domain, a cell is split into its children
     * whenever it covers an existing finer cell. The returned leaves (one set
     * per level, indexed by level) partition the domain.
     */
    template <class Mesh>
    std::vector<typename Mesh::lca_type> cell_cover(const Mesh& mesh)
    {
        using lca_type   = typename Mesh::lca_type;
        using value_t    = typename Mesh::value_t;
        using mesh_id_t  = typename Mesh::mesh_id_t;
        constexpr auto d = Mesh::dim;

        const auto& origin  = mesh.origin_point();
        const double factor = mesh.scaling_factor();
        const std::size_t L = mesh.max_level();

        // cells of `points`' level whose corners all belong to `points`
        const auto corner_cells = [&](const lca_type& points)
        {
            lca_type cells = points;
            for (std::size_t corner = 1; corner < (std::size_t{1} << d); ++corner)
            {
                xt::xtensor_fixed<value_t, xt::xshape<d>> shift;
                for (std::size_t dir = 0; dir < d; ++dir)
                {
                    shift[dir] = -static_cast<value_t>((corner >> dir) & 1u);
                }
                cells = lca_type(intersection(cells, translate(points, shift)), origin, factor);
            }
            return cells;
        };

        std::vector<lca_type> existing(L + 1);
        for (std::size_t level = mesh.min_level(); level <= L; ++level)
        {
            existing[level] = corner_cells(mesh[mesh_id_t::reference][level]);
        }

        // cells to split: those covering an existing finer cell
        std::vector<lca_type> split(L + 1);
        split[L] = lca_type(L, origin, factor);
        for (std::size_t level = L; level-- > mesh.min_level();)
        {
            split[level] = lca_type(union_(existing[level + 1], split[level + 1]).on(level), origin, factor);
        }

        std::vector<lca_type> leaves(L + 1);
        lca_type present = corner_cells(mesh.domain(mesh.min_level()));
        for (std::size_t level = mesh.min_level(); level <= L; ++level)
        {
            leaves[level] = lca_type(difference(present, split[level]), origin, factor);
            if (level < L)
            {
                present = lca_type(intersection(present, split[level]).on(level + 1), origin, factor);
            }
        }
        return leaves;
    }

    /**
     * @brief Writes the fields of a point-centred mesh on cells that tile the
     * whole domain (cell_cover), as XDMF with inline XML data.
     *
     * The fields are attached to the cell corners (Center="Node"), so
     * ParaView interpolates them inside each cell, which is how point values
     * are meant to be read; the level is a cell attribute. A corner that the
     * mesh does not store takes the value of the multiresolution
     * reconstruction. The fields must have their ghosts up to date.
     */
    template <class Mesh, class... Fields>
    void save_cells(const std::filesystem::path& path, const std::string& filename, const Mesh& mesh, const Fields&... fields)
    {
        using value_t    = typename Mesh::value_t;
        constexpr auto d = Mesh::dim;
        static_assert(d >= 1 && d <= 3);

        std::filesystem::create_directories(path);
        std::ofstream out(path / (filename + ".xdmf"));
        if (!out)
        {
            throw std::runtime_error(fmt::format("save_cells: cannot open {}", (path / (filename + ".xdmf")).string()));
        }

        const std::size_t L = mesh.max_level();
        const auto leaves   = cell_cover(mesh);

        // corners in the vertex order of XDMF segments, quadrilaterals and hexahedra
        constexpr std::size_t n_corners = std::size_t{1} << d;
        std::array<std::array<value_t, 3>, n_corners> corners{};
        if constexpr (d == 1)
        {
            corners = {{{0, 0, 0}, {1, 0, 0}}};
        }
        else if constexpr (d == 2)
        {
            corners = {{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}}};
        }
        else
        {
            corners = {{{0, 0, 0}, {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 0, 1}, {1, 0, 1}, {1, 1, 1}, {0, 1, 1}}};
        }

        // vertices are shared between cells: number them by their finest-level coordinates
        std::map<std::array<value_t, d>, std::size_t> vertex_id;
        std::vector<std::pair<std::size_t, point_coords_t<Mesh>>> vertices; // level and coordinates of the first cell using it
        std::string connectivity;
        std::string cell_levels;
        std::size_t n_cells = 0;
        for (std::size_t level = mesh.min_level(); level <= L; ++level)
        {
            detail::for_each_point<Mesh>(leaves[level],
                                         [&](const auto& cell)
                                         {
                                             for (const auto& c : corners)
                                             {
                                                 point_coords_t<Mesh> p;
                                                 std::array<value_t, d> key;
                                                 for (std::size_t dir = 0; dir < d; ++dir)
                                                 {
                                                     p[dir]   = cell[dir] + c[dir];
                                                     key[dir] = p[dir] << (L - level);
                                                 }
                                                 auto [it, inserted] = vertex_id.emplace(key, vertices.size());
                                                 if (inserted)
                                                 {
                                                     vertices.emplace_back(level, p);
                                                 }
                                                 connectivity += fmt::format("{} ", it->second);
                                             }
                                             connectivity += "\n";
                                             cell_levels += fmt::format("{}\n", level);
                                             ++n_cells;
                                         });
        }

        std::string coordinates;
        for (const auto& [level, p] : vertices)
        {
            const double h = mesh.cell_length(level);
            for (std::size_t dir = 0; dir < 3; ++dir)
            {
                coordinates += fmt::format("{} ", dir < d ? mesh.origin_point()[dir] + h * static_cast<double>(p[dir]) : 0.);
            }
            coordinates += "\n";
        }

        const auto attribute = [&](const auto& field)
        {
            reconstruction_cache_t<Mesh> cache;
            std::string values;
            for (const auto& [level, p] : vertices)
            {
                values += fmt::format("{}\n", reconstructed_value(field, level, p, cache));
            }
            return fmt::format(R"(      <Attribute Name="{}" AttributeType="Scalar" Center="Node">
        <DataItem Dimensions="{}" NumberType="Float" Precision="8" Format="XML">
{}        </DataItem>
      </Attribute>
)",
                               field.name(),
                               vertices.size(),
                               values);
        };
        std::string attributes;
        ((attributes += attribute(fields)), ...);

        const char* topology = d == 1 ? "Polyline" : (d == 2 ? "Quadrilateral" : "Hexahedron");
        out << fmt::format(R"(<?xml version="1.0" ?>
<Xdmf Version="3.0">
  <Domain>
    <Grid Name="{}" GridType="Uniform">
      <Topology TopologyType="{}" NumberOfElements="{}" NodesPerElement="{}">
        <DataItem Dimensions="{} {}" NumberType="Int" Format="XML">
{}        </DataItem>
      </Topology>
      <Geometry GeometryType="XYZ">
        <DataItem Dimensions="{} 3" NumberType="Float" Precision="8" Format="XML">
{}        </DataItem>
      </Geometry>
      <Attribute Name="level" AttributeType="Scalar" Center="Cell">
        <DataItem Dimensions="{}" NumberType="Int" Format="XML">
{}        </DataItem>
      </Attribute>
{}    </Grid>
  </Domain>
</Xdmf>
)",
                           filename,
                           topology,
                           n_cells,
                           n_corners,
                           n_cells,
                           n_corners,
                           connectivity,
                           vertices.size(),
                           coordinates,
                           n_cells,
                           cell_levels,
                           attributes);
    }

} // namespace samurai::fd
