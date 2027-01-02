// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <filesystem>
#include <map>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <highfive/H5Easy.hpp>
#include <pugixml.hpp>

#include "../../algorithm.hpp"
#include "../../io/hdf5.hpp"
#include "../../subset/node.hpp"
#include "point_mesh.hpp"
#include "point_mr.hpp"

namespace samurai::fd
{
    namespace detail
    {
        /**
         * @brief An HDF5 file and its XDMF description, written the way
         * samurai::save writes them: `<path>/<filename>.h5` holds the
         * datasets, `<path>/<filename>.xdmf` points to them and is written
         * when the object is destroyed.
         *
         * The point-centred mesh is sequential, so under MPI each process
         * writes its own file (MPI_COMM_SELF).
         */
        class PointHdf5 : public samurai::Hdf5<PointHdf5>
        {
          public:

            using base_t = samurai::Hdf5<PointHdf5>;

            PointHdf5(const std::filesystem::path& path, const std::string& filename)
#ifdef SAMURAI_WITH_MPI
                : base_t(path, filename, MPI_COMM_SELF)
#else
                : base_t(path, filename)
#endif
                , m_filename(filename)
            {
            }

            /// A uniform grid under the XDMF domain.
            pugi::xml_node grid(const std::string& name)
            {
                auto grid                         = this->domain().append_child("Grid");
                grid.append_attribute("Name")     = name.c_str();
                grid.append_attribute("GridType") = "Uniform";
                return grid;
            }

            /**
             * @brief Writes `data`, of shape `shape`, as the dataset `h5_path`
             * and appends to `parent` the XDMF DataItem that refers to it.
             */
            template <class T>
            void write(pugi::xml_node parent, const std::string& h5_path, const std::vector<T>& data, const std::vector<std::size_t>& shape)
            {
                auto dataset = this->file().createDataSet<T>(h5_path, HighFive::DataSpace(shape));
                if (!data.empty())
                {
                    dataset.write_raw(data.data());
                }

                std::string dimensions;
                for (std::size_t d = 0; d < shape.size(); ++d)
                {
                    dimensions += fmt::format("{}{}", d == 0 ? "" : " ", shape[d]);
                }
                const char* number_type = "UInt";
                if constexpr (std::is_floating_point_v<T>)
                {
                    number_type = "Float";
                }
                else if constexpr (std::is_signed_v<T>)
                {
                    number_type = "Int";
                }
                auto item                           = parent.append_child("DataItem");
                item.append_attribute("Dimensions") = dimensions.c_str();
                item.append_attribute("NumberType") = number_type;
                item.append_attribute("Precision")  = sizeof(T);
                item.append_attribute("Format")     = "HDF";
                item.text()                         = fmt::format("{}.h5:{}", m_filename, h5_path).c_str();
            }

            /// Writes a scalar attribute of `grid`, centred on its nodes or its cells.
            template <class T>
            void
            attribute(pugi::xml_node grid, const std::string& name, const char* center, const std::string& h5_path, const std::vector<T>& values)
            {
                auto attribute                              = grid.append_child("Attribute");
                attribute.append_attribute("Name")          = name.c_str();
                attribute.append_attribute("AttributeType") = "Scalar";
                attribute.append_attribute("Center")        = center;
                write(attribute, h5_path, values, {values.size()});
            }

          private:

            std::string m_filename;
        };

        template <class Field>
        void check_scalar_point_field()
        {
            static_assert(Field::n_comp == 1, "the point-centred writers handle scalar fields only");
        }
    }

    /**
     * @brief Writes the real points of a point-centred mesh as a point cloud
     * (XDMF Polyvertex topology), with the level and the given scalar fields
     * as point attributes, in `<path>/<filename>.h5` and its XDMF description
     * `<path>/<filename>.xdmf`, like samurai::save.
     *
     * In ParaView, display it with the "Point Gaussian" representation. The
     * values are point values, not cell averages, so the file deliberately
     * contains no cells: save_cells gives a view of the whole domain.
     */
    template <class Mesh, class... Fields>
    void save_points(const std::filesystem::path& path, const std::string& filename, const Mesh& mesh, const Fields&... fields)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;
        (detail::check_scalar_point_field<Fields>(), ...);

        std::filesystem::create_directories(path);
        detail::PointHdf5 h5(path, filename);

        const auto& real    = mesh[mesh_id_t::cells];
        const std::size_t n = real.nb_cells();

        std::vector<double> coordinates;
        std::vector<std::size_t> levels;
        coordinates.reserve(3 * n);
        levels.reserve(n);
        for_each_cell(real,
                      [&](const auto& cell)
                      {
                          const auto x = cell.corner();
                          for (std::size_t d = 0; d < 3; ++d)
                          {
                              coordinates.push_back(d < Mesh::dim ? x[d] : 0.);
                          }
                          levels.push_back(cell.level);
                      });

        auto grid                                     = h5.grid("points");
        auto topology                                 = grid.append_child("Topology");
        topology.append_attribute("TopologyType")     = "Polyvertex";
        topology.append_attribute("NumberOfElements") = n;
        topology.append_attribute("NodesPerElement")  = 1;
        auto geometry                                 = grid.append_child("Geometry");
        geometry.append_attribute("GeometryType")     = "XYZ";
        h5.write(geometry, "/points/coordinates", coordinates, {n, 3});
        h5.attribute(grid, "level", "Node", "/points/level", levels);

        const auto save_field = [&](const auto& field)
        {
            std::vector<double> values;
            values.reserve(n);
            for_each_cell(real,
                          [&](const auto& cell)
                          {
                              values.push_back(field[cell]);
                          });
            h5.attribute(grid, field.name(), "Node", fmt::format("/fields/{}", field.name()), values);
        };
        (save_field(fields), ...);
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
     * whole domain (cell_cover), in `<path>/<filename>.h5` and its XDMF
     * description `<path>/<filename>.xdmf`, like samurai::save.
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
        (detail::check_scalar_point_field<Fields>(), ...);

        std::filesystem::create_directories(path);
        detail::PointHdf5 h5(path, filename);

        const std::size_t L = mesh.max_level();
        const auto leaves   = cell_cover(mesh);

        // corners in the vertex order of XDMF segments, quadrilaterals and hexahedra
        const auto corners              = get_element(std::integral_constant<std::size_t, d>{});
        constexpr std::size_t n_corners = std::size_t{1} << d;

        // vertices are shared between cells: number them by their finest-level coordinates
        std::map<std::array<value_t, d>, std::size_t> vertex_id;
        std::vector<std::pair<std::size_t, point_coords_t<Mesh>>> vertices; // level and coordinates of the first cell using it
        std::vector<std::size_t> connectivity;
        std::vector<std::size_t> cell_levels;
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
                                                 connectivity.push_back(it->second);
                                             }
                                             cell_levels.push_back(level);
                                         });
        }
        const std::size_t n_cells    = cell_levels.size();
        const std::size_t n_vertices = vertices.size();

        std::vector<double> coordinates;
        coordinates.reserve(3 * n_vertices);
        for (const auto& [level, p] : vertices)
        {
            const double h = mesh.cell_length(level);
            for (std::size_t dir = 0; dir < 3; ++dir)
            {
                coordinates.push_back(dir < d ? mesh.origin_point()[dir] + h * static_cast<double>(p[dir]) : 0.);
            }
        }

        auto grid                                     = h5.grid("cells");
        auto topology                                 = grid.append_child("Topology");
        topology.append_attribute("TopologyType")     = element_type(d).c_str();
        topology.append_attribute("NumberOfElements") = n_cells;
        topology.append_attribute("NodesPerElement")  = n_corners;
        h5.write(topology, "/mesh/connectivity", connectivity, {n_cells, n_corners});
        auto geometry                             = grid.append_child("Geometry");
        geometry.append_attribute("GeometryType") = "XYZ";
        h5.write(geometry, "/mesh/points", coordinates, {n_vertices, 3});
        h5.attribute(grid, "level", "Cell", "/mesh/level", cell_levels);

        const auto save_field = [&](const auto& field)
        {
            reconstruction_cache_t<Mesh> cache;
            std::vector<double> values;
            values.reserve(n_vertices);
            for (const auto& [level, p] : vertices)
            {
                values.push_back(reconstructed_value(field, level, p, cache));
            }
            h5.attribute(grid, field.name(), "Node", fmt::format("/fields/{}", field.name()), values);
        };
        (save_field(fields), ...);
    }

} // namespace samurai::fd
