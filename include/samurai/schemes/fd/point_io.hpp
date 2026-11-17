// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <fmt/format.h>

#include "../../algorithm.hpp"
#include "point_mesh.hpp"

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

} // namespace samurai::fd
