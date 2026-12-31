// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <locale>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "surface.hpp"

namespace samurai
{
    namespace detail
    {
        /// Collects what a surface file holds.
        template <std::size_t dim>
        struct SurfaceBuilder
        {
            using surface_t = Surface<dim>;

            std::vector<typename surface_t::point_t> vertices;
            std::vector<typename surface_t::facet_t> facets;
            std::vector<std::size_t> facet_labels;
            std::vector<LabelNames> labels;
            std::map<LabelNames, std::size_t> label_of;

            void add_facet(const typename surface_t::facet_t& facet, const LabelNames& names)
            {
                const auto [it, is_new] = label_of.try_emplace(names, labels.size());
                if (is_new)
                {
                    labels.push_back(names);
                }
                facets.push_back(facet);
                facet_labels.push_back(it->second);
            }

            surface_t build()
            {
                return {vertices, facets, facet_labels, std::move(labels)};
            }
        };

        [[noreturn]] inline void surface_error(const std::filesystem::path& path, std::size_t line, const std::string& message)
        {
            throw std::runtime_error("samurai::read_surface: " + path.string() + ":" + std::to_string(line) + ": " + message);
        }

        /// Reads the vertices (v), the polygons (f, in 3D) or the lines (l, in 2D), the groups (g) and the
        /// materials (usemtl). The other keywords do not change the shape.
        template <std::size_t dim>
        Surface<dim> read_obj(const std::filesystem::path& path, std::istream& file)
        {
            SurfaceBuilder<dim> builder;
            LabelNames groups;
            std::string material;
            LabelNames names;

            std::string line;
            std::size_t line_number = 0;
            while (std::getline(file, line))
            {
                ++line_number;
                std::istringstream words(line);
                words.imbue(std::locale::classic());
                std::string keyword;
                words >> keyword;
                if (keyword == "v")
                {
                    std::array<double, 3> x{};
                    if (!(words >> x[0] >> x[1]) || (dim == 3 && !(words >> x[2])))
                    {
                        surface_error(path, line_number, "a vertex needs " + std::to_string(dim) + " coordinates.");
                    }
                    auto& vertex = builder.vertices.emplace_back();
                    std::copy_n(x.begin(), dim, vertex.begin());
                }
                else if (keyword == "g" || keyword == "usemtl")
                {
                    if (keyword == "g")
                    {
                        groups.assign(std::istream_iterator<std::string>(words), {});
                    }
                    else
                    {
                        material.clear();
                        words >> material;
                    }
                    names = groups;
                    if (!material.empty() && std::find(names.begin(), names.end(), material) == names.end())
                    {
                        names.push_back(material);
                    }
                }
                else if (keyword == (dim == 3 ? "f" : "l"))
                {
                    std::vector<std::size_t> polygon;
                    std::string word;
                    while (words >> word)
                    {
                        // "7", "7/1" or "7/1/3"; a negative index counts from the last vertex.
                        long long index = 0;
                        try
                        {
                            index = std::stoll(word);
                        }
                        catch (const std::logic_error&)
                        {
                            surface_error(path, line_number, "'" + word + "' is not a vertex index.");
                        }
                        const auto nb_vertices = static_cast<long long>(builder.vertices.size());
                        index                  = index < 0 ? nb_vertices + index : index - 1;
                        if (index < 0 || index >= nb_vertices)
                        {
                            surface_error(path, line_number, "the vertex '" + word + "' does not exist.");
                        }
                        polygon.push_back(static_cast<std::size_t>(index));
                    }
                    if (polygon.size() < dim)
                    {
                        surface_error(path, line_number, "at least " + std::to_string(dim) + " vertices are needed.");
                    }
                    for (std::size_t i = dim - 1; i < polygon.size(); ++i)
                    {
                        if constexpr (dim == 2)
                        {
                            builder.add_facet({polygon[i - 1], polygon[i]}, names);
                        }
                        else
                        {
                            builder.add_facet({polygon[0], polygon[i - 1], polygon[i]}, names);
                        }
                    }
                }
            }
            return builder.build();
        }

        inline Surface<3> read_ascii_stl(const std::filesystem::path& path, std::istream& file)
        {
            SurfaceBuilder<3> builder;
            LabelNames names;
            std::size_t first = 0; // first vertex of the current facet

            std::string line;
            std::size_t line_number = 0;
            while (std::getline(file, line))
            {
                ++line_number;
                std::istringstream words(line);
                words.imbue(std::locale::classic());
                std::string keyword;
                words >> keyword;
                if (keyword == "solid")
                {
                    std::string name;
                    std::getline(words >> std::ws, name);
                    name.erase(name.find_last_not_of(" \t\r") + 1);
                    names = name.empty() ? LabelNames{} : LabelNames{name};
                }
                else if (keyword == "facet")
                {
                    first = builder.vertices.size();
                }
                else if (keyword == "vertex")
                {
                    auto& x = builder.vertices.emplace_back();
                    if (!(words >> x[0] >> x[1] >> x[2]))
                    {
                        surface_error(path, line_number, "a vertex needs 3 coordinates.");
                    }
                }
                else if (keyword == "endfacet")
                {
                    if (builder.vertices.size() != first + 3)
                    {
                        surface_error(path, line_number, "a facet needs 3 vertices.");
                    }
                    builder.add_facet({first, first + 1, first + 2}, names);
                    first = builder.vertices.size();
                }
            }
            return builder.build();
        }

        /// 80 bytes of comment, the number of triangles, then for each one its normal, its 3 vertices and 2
        /// bytes of attributes. The numbers are little-endian, with 4 bytes each.
        inline Surface<3> read_binary_stl(const std::string& bytes)
        {
            auto number_at = [&](std::size_t position)
            {
                std::uint32_t n = 0;
                for (std::size_t i = 0; i < 4; ++i)
                {
                    n |= static_cast<std::uint32_t>(static_cast<unsigned char>(bytes[position + i])) << (8 * i);
                }
                return n;
            };
            SurfaceBuilder<3> builder;
            const std::size_t nb_facets = number_at(80);
            for (std::size_t facet = 0; facet < nb_facets; ++facet)
            {
                for (std::size_t vertex = 0; vertex < 3; ++vertex)
                {
                    auto& x = builder.vertices.emplace_back();
                    for (std::size_t d = 0; d < 3; ++d)
                    {
                        x[d] = std::bit_cast<float>(number_at(84 + 50 * facet + 12 + 12 * vertex + 4 * d));
                    }
                }
                builder.add_facet({3 * facet, 3 * facet + 1, 3 * facet + 2}, {});
            }
            return builder.build();
        }

        inline Surface<3> read_stl(const std::filesystem::path& path, std::istream& file)
        {
            const std::string bytes(std::istreambuf_iterator<char>(file), {});
            // Some binary files start with "solid" too: the size tells them apart.
            if (bytes.size() >= 84)
            {
                std::size_t nb_facets = 0;
                for (std::size_t i = 0; i < 4; ++i)
                {
                    nb_facets |= static_cast<std::size_t>(static_cast<unsigned char>(bytes[80 + i])) << (8 * i);
                }
                if (bytes.size() == 84 + 50 * nb_facets)
                {
                    return read_binary_stl(bytes);
                }
            }
            if (bytes.compare(0, 5, "solid") != 0)
            {
                throw std::runtime_error("samurai::read_surface: " + path.string() + " is not a complete STL file.");
            }
            std::istringstream text(bytes);
            return read_ascii_stl(path, text);
        }
    }

    /**
     * Reads a surface from a file, chosen by its extension.
     *
     * - `.obj`, in 3D: the polygons, cut into triangles. In 2D: the lines (keyword `l`), with the first two
     *   coordinates of the vertices. The groups and the materials give the names of the labels.
     * - `.stl`, in 3D, text or binary. The name of each solid of a text file gives the name of its label.
     *
     * A surface with holes is closed (see `Surface`), with a warning on the standard error.
     *
     * @throws std::runtime_error if the file cannot be read
     * @throws std::invalid_argument if the facets do not form a surface (see `Surface`)
     */
    template <std::size_t dim>
    Surface<dim> read_surface(const std::filesystem::path& path)
    {
        std::ifstream file(path, std::ios::binary);
        if (!file)
        {
            throw std::runtime_error("samurai::read_surface: cannot open " + path.string() + ".");
        }
        std::string extension = path.extension().string();
        std::transform(extension.begin(),
                       extension.end(),
                       extension.begin(),
                       [](unsigned char c)
                       {
                           return static_cast<char>(std::tolower(c));
                       });

        Surface<dim> surface;
        if (extension == ".obj")
        {
            surface = detail::read_obj<dim>(path, file);
        }
        else if (extension == ".stl" && dim == 3)
        {
            if constexpr (dim == 3)
            {
                surface = detail::read_stl(path, file);
            }
        }
        else
        {
            throw std::runtime_error("samurai::read_surface: " + path.string() + ": the " + std::to_string(dim)
                                     + "D surfaces are read from " + (dim == 3 ? ".obj and .stl files." : ".obj files."));
        }
        if (surface.nb_facets() == 0)
        {
            throw std::runtime_error("samurai::read_surface: " + path.string() + " holds no " + (dim == 3 ? "face." : "line."));
        }
        if (surface.nb_open_edges() > 0)
        {
            std::cerr << "Warning: the surface " << path.string() << " has holes, with " << surface.nb_open_edges()
                      << (dim == 3 ? " open edges" : " open ends") << ". They have been filled to define its inside." << std::endl;
        }
        return surface;
    }
}
