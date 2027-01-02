// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../box.hpp"
#include "exact_predicates.hpp"

namespace samurai
{
    namespace detail
    {
        /// Gives a vector the length 1. Returns false, and leaves it as it is, when it has no direction.
        template <class Vector>
        bool normalize(Vector& v)
        {
            double largest = 0.;
            for (const double x : v)
            {
                if (!std::isfinite(x))
                {
                    return false;
                }
                largest = std::max(largest, std::abs(x));
            }
            if (largest == 0.)
            {
                return false;
            }
            // Divided by the largest component first: its square could overflow or vanish.
            double sum = 0.;
            for (std::size_t d = 0; d < v.size(); ++d)
            {
                sum += (v[d] / largest) * (v[d] / largest);
            }
            const double norm = std::sqrt(sum);
            for (std::size_t d = 0; d < v.size(); ++d)
            {
                v[d] = v[d] / largest / norm;
            }
            return true;
        }
    }

    /// The names given to one part of the boundary of a geometry: the groups and the material of a surface
    /// file, and those added by `Geometry::named()` and `Geometry::label()`.
    using LabelNames = std::vector<std::string>;

    /**
     * A closed surface made of facets: segments in 2D, triangles in 3D.
     *
     * The facets are oriented outwards: a 2D contour turns counterclockwise, and the vertices of a triangle
     * turn counterclockwise when seen from outside. The boundary of a cavity turns the other way. The facets
     * may form several bodies, which may overlap.
     *
     * A point is inside when the surface winds around it (nonzero winding number). The answer is exact: it
     * does not depend on a tolerance, and a point that lies on a facet is on the side given by the shift
     * described in `exact_predicates.hpp`.
     *
     * A surface with holes is closed when it is built: each hole is filled with a cone that joins its rim to
     * the mean of the vertices of this rim. `nb_open_edges()` tells whether this happened.
     *
     * @tparam dim_ 2 or 3
     */
    template <std::size_t dim_>
    class Surface
    {
        static_assert(dim_ == 2 || dim_ == 3, "a surface has segments in 2D or triangles in 3D");

      public:

        static constexpr std::size_t dim = dim_;
        using point_t                    = std::array<double, dim>;
        using facet_t                    = std::array<std::size_t, dim>;

        /// The signs are exact for coordinates that are 0 or have a magnitude between these two. A vertex must
        /// have such coordinates. In a query, a coordinate below `min_coordinate` counts as 0, and one that is not
        /// finite or is above `max_coordinate` throws std::invalid_argument.
        static constexpr double min_coordinate = detail::exact::min_coordinate;
        static constexpr double max_coordinate = detail::exact::max_coordinate;

        /// A facet met by the segment from p to q, at p + t (q - p).
        struct Hit
        {
            double t;
            std::size_t facet;
            bool outwards; ///< the segment crosses the facet along its normal
        };

        Surface() = default;

        /// @param vertices the vertices; those at the same position are merged
        /// @param facets the vertex indices of each facet; those with a repeated vertex are dropped
        /// @param facet_labels for each facet, the index of its label in `labels`; empty when all have label 0
        /// @param labels the names of each label
        /// @throws std::invalid_argument if an index is out of range, if a coordinate is not finite or is not 0
        ///         nor between `min_coordinate` and `max_coordinate` in magnitude, or if two facets that share an
        ///         edge have opposite orientations
        Surface(const std::vector<point_t>& vertices,
                const std::vector<facet_t>& facets,
                const std::vector<std::size_t>& facet_labels = {},
                std::vector<LabelNames> labels               = {LabelNames{}});

        /// Number of facets, those that fill the holes included.
        std::size_t nb_facets() const
        {
            return m_facets.size();
        }

        /// Number of edges (of end points in 2D) around the holes that were filled.
        std::size_t nb_open_edges() const
        {
            return m_nb_open_edges;
        }

        /// The names of each label.
        const std::vector<LabelNames>& labels() const
        {
            return m_labels;
        }

        /// The label of a facet, an index in `labels()`. `facet` must be below `nb_facets()`: it is not checked.
        /// The facets are not in the order given to the constructor.
        std::size_t facet_label(std::size_t facet) const
        {
            return m_facet_labels[facet];
        }

        /// The unit normal of a facet, outwards. `facet` must be below `nb_facets()`: it is not checked. The
        /// normal is 0 for a triangle whose vertices are aligned, which no segment meets.
        point_t normal(std::size_t facet) const;

        /// The smallest box that holds the surface. Both corners are 0 for a surface without facets.
        Box<double, dim> box() const;

        /// The volume inside the surface (the area in 2D), each region being counted as many times as the
        /// surface winds around it. Negative when the facets are oriented inwards.
        double volume() const;

        /// How many times the surface winds around a point: 0 outside, 1 inside a single body.
        int winding_number(const point_t& p) const;

        /// Whether a point is inside. A point on the surface is on the side given by the shift described in
        /// `exact_predicates.hpp`.
        bool contains(const point_t& p) const
        {
            return winding_number(p) != 0;
        }

        /// Replaces `hits` by the facets met by the segment from p to q, by increasing t.
        void hits(const point_t& p, const point_t& q, std::vector<Hit>& hits) const;

        /// Whether the surface goes through a closed box, up to rounding errors.
        bool meets(const point_t& min_corner, const point_t& max_corner) const;

      private:

        using facet_points_t = std::array<point_t, dim>;

        struct Bounds
        {
            point_t min;
            point_t max;

            Bounds()
            {
                min.fill(std::numeric_limits<double>::max());
                max.fill(std::numeric_limits<double>::lowest());
            }

            void add(const point_t& p)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    min[d] = std::min(min[d], p[d]);
                    max[d] = std::max(max[d], p[d]);
                }
            }

            bool overlaps(const Bounds& other) const
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    if (min[d] > other.max[d] || max[d] < other.min[d])
                    {
                        return false;
                    }
                }
                return true;
            }
        };

        /// Node of a binary tree of boxes. A leaf (count > 0) holds the facets [first, first + count);
        /// the children of the others are the next node and the node `first`.
        struct Node
        {
            Bounds bounds;
            std::size_t first;
            std::size_t count;
        };

        static constexpr std::size_t leaf_size = 4;

        /// The point of a query, with coordinates for which the signs are exact.
        static point_t checked(point_t p)
        {
            for (auto& x : p)
            {
                if (!(std::abs(x) <= max_coordinate))
                {
                    std::ostringstream message;
                    message << "samurai::Surface: a query has the coordinate " << x << ", which is not between " << -max_coordinate
                            << " and " << max_coordinate << ".";
                    throw std::invalid_argument(message.str());
                }
                x = std::abs(x) < min_coordinate ? 0. : x;
            }
            return p;
        }

        facet_points_t points(std::size_t facet) const
        {
            facet_points_t p;
            for (std::size_t k = 0; k < dim; ++k)
            {
                p[k] = m_vertices[m_facets[facet][k]];
            }
            return p;
        }

        void
        add_facets(const std::vector<point_t>& vertices, const std::vector<facet_t>& facets, const std::vector<std::size_t>& facet_labels);
        void fill_holes();
        void build_tree();
        void build_node(std::vector<std::size_t>& order, const std::vector<point_t>& centers, std::size_t begin, std::size_t end);

        /// Calls f(facet) for the facets of the leaves whose box overlaps `bounds`, until it returns true.
        template <class Func>
        bool any_facet_near(const Bounds& bounds, Func&& f) const;

        static bool facet_meets_box(const facet_points_t& facet, const point_t& center, const point_t& half_length);

        std::vector<point_t> m_vertices;
        std::vector<facet_t> m_facets;
        std::vector<std::size_t> m_facet_labels;
        std::vector<LabelNames> m_labels{LabelNames{}};
        std::vector<Node> m_nodes;
        std::size_t m_nb_open_edges = 0;
    };

    template <std::size_t dim_>
    Surface<dim_>::Surface(const std::vector<point_t>& vertices,
                           const std::vector<facet_t>& facets,
                           const std::vector<std::size_t>& facet_labels,
                           std::vector<LabelNames> labels)
        : m_labels(std::move(labels))
    {
        add_facets(vertices, facets, facet_labels);
        fill_holes();
        build_tree();
    }

    template <std::size_t dim_>
    void Surface<dim_>::add_facets(const std::vector<point_t>& vertices,
                                   const std::vector<facet_t>& facets,
                                   const std::vector<std::size_t>& facet_labels)
    {
        if (!facet_labels.empty() && facet_labels.size() != facets.size())
        {
            throw std::invalid_argument("samurai::Surface: there are " + std::to_string(facet_labels.size()) + " facet labels for "
                                        + std::to_string(facets.size()) + " facets.");
        }

        std::map<point_t, std::size_t> index_of;
        std::vector<std::size_t> merged(vertices.size());
        for (std::size_t i = 0; i < vertices.size(); ++i)
        {
            point_t p = vertices[i];
            for (auto& x : p)
            {
                if (!(std::abs(x) <= max_coordinate) || (x != 0. && std::abs(x) < min_coordinate))
                {
                    std::ostringstream message;
                    message << "samurai::Surface: the vertex " << i << " has the coordinate " << x
                            << ", which must be 0 or have a magnitude between " << min_coordinate << " and " << max_coordinate << ".";
                    throw std::invalid_argument(message.str());
                }
                x += 0.; // -0. and 0. are the same position
            }
            const auto [it, is_new] = index_of.try_emplace(p, m_vertices.size());
            if (is_new)
            {
                m_vertices.push_back(p);
            }
            merged[i] = it->second;
        }

        for (std::size_t i = 0; i < facets.size(); ++i)
        {
            const std::size_t label = facet_labels.empty() ? 0 : facet_labels[i];
            if (label >= m_labels.size())
            {
                throw std::invalid_argument("samurai::Surface: the facet " + std::to_string(i) + " has the label " + std::to_string(label)
                                            + ", but there are " + std::to_string(m_labels.size()) + " labels.");
            }
            facet_t facet;
            for (std::size_t k = 0; k < dim; ++k)
            {
                if (facets[i][k] >= vertices.size())
                {
                    throw std::invalid_argument("samurai::Surface: the facet " + std::to_string(i) + " has the vertex "
                                                + std::to_string(facets[i][k]) + ", but there are " + std::to_string(vertices.size())
                                                + " vertices.");
                }
                facet[k] = merged[facets[i][k]];
            }
            bool repeated = facet[0] == facet[1];
            if constexpr (dim == 3)
            {
                repeated = repeated || facet[1] == facet[2] || facet[2] == facet[0];
            }
            if (!repeated)
            {
                m_facets.push_back(facet);
                m_facet_labels.push_back(label);
            }
        }
    }

    // The boundary of a chain of facets is a union of cycles, so joining each of its edges to a common point
    // closes the surface, whatever the shape of the holes.
    template <std::size_t dim_>
    void Surface<dim_>::fill_holes()
    {
        // Union-find on the vertices, to give each hole its own center.
        std::vector<std::size_t> parent(m_vertices.size());
        std::iota(parent.begin(), parent.end(), std::size_t{0});
        auto root = [&](std::size_t i)
        {
            while (parent[i] != i)
            {
                parent[i] = parent[parent[i]];
                i         = parent[i];
            }
            return i;
        };

        // The faces of the facets (edges in 3D, end points in 2D) that are not matched by an opposite one.
        struct Rim
        {
            int balance       = 0; // number of facets that go through it forwards, minus backwards
            std::size_t label = 0;
        };

        std::map<std::array<std::size_t, dim - 1>, Rim> rims;
        for (std::size_t i = 0; i < m_facets.size(); ++i)
        {
            const auto& facet = m_facets[i];
            auto add          = [&](std::array<std::size_t, dim - 1> key, int way)
            {
                auto& rim = rims[key];
                rim.balance += way;
                rim.label = m_facet_labels[i];
            };
            if constexpr (dim == 2)
            {
                add({facet[0]}, -1);
                add({facet[1]}, 1);
                parent[root(facet[0])] = root(facet[1]);
            }
            else
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const std::size_t a = facet[k];
                    const std::size_t b = facet[(k + 1) % 3];
                    add({std::min(a, b), std::max(a, b)}, a < b ? 1 : -1);
                }
            }
        }

        std::size_t nb_conflicts = 0;
        for (auto it = rims.begin(); it != rims.end();)
        {
            if (std::abs(it->second.balance) > 1)
            {
                ++nb_conflicts;
            }
            it = it->second.balance == 0 ? rims.erase(it) : std::next(it);
        }
        if (nb_conflicts > 0)
        {
            throw std::invalid_argument("samurai::Surface: the facets have opposite orientations on the two sides of "
                                        + std::to_string(nb_conflicts) + (dim == 2 ? " vertices" : " edges")
                                        + ". Orient all of them outwards in the tool that wrote the surface.");
        }
        m_nb_open_edges = rims.size();

        if constexpr (dim == 3)
        {
            for (const auto& [edge, rim] : rims)
            {
                parent[root(edge[0])] = root(edge[1]);
            }
        }

        std::map<std::size_t, std::vector<std::size_t>> rim_vertices;
        for (const auto& [face, rim] : rims)
        {
            for (const auto v : face)
            {
                rim_vertices[root(v)].push_back(v);
            }
        }
        std::map<std::size_t, std::size_t> center_of;
        for (const auto& [hole, on_rim] : rim_vertices)
        {
            point_t center{};
            for (const auto v : on_rim)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    center[d] += m_vertices[v][d] / static_cast<double>(on_rim.size());
                }
            }
            center_of[hole] = m_vertices.size();
            m_vertices.push_back(center);
        }

        for (const auto& [face, rim] : rims)
        {
            const std::size_t center = center_of[root(face[0])];
            if constexpr (dim == 2)
            {
                m_facets.push_back(rim.balance > 0 ? facet_t{face[0], center} : facet_t{center, face[0]});
            }
            else
            {
                m_facets.push_back(rim.balance > 0 ? facet_t{face[1], face[0], center} : facet_t{face[0], face[1], center});
            }
            m_facet_labels.push_back(rim.label);
        }
    }

    template <std::size_t dim_>
    void Surface<dim_>::build_tree()
    {
        if (m_facets.empty())
        {
            return;
        }
        std::vector<point_t> centers(m_facets.size());
        for (std::size_t i = 0; i < m_facets.size(); ++i)
        {
            Bounds bounds;
            for (const auto& p : points(i))
            {
                bounds.add(p);
            }
            for (std::size_t d = 0; d < dim; ++d)
            {
                centers[i][d] = 0.5 * bounds.min[d] + 0.5 * bounds.max[d];
            }
        }
        std::vector<std::size_t> order(m_facets.size());
        std::iota(order.begin(), order.end(), std::size_t{0});
        build_node(order, centers, 0, order.size());

        // Store the facets in the order of the leaves.
        std::vector<facet_t> facets(m_facets.size());
        std::vector<std::size_t> facet_labels(m_facets.size());
        for (std::size_t i = 0; i < order.size(); ++i)
        {
            facets[i]       = m_facets[order[i]];
            facet_labels[i] = m_facet_labels[order[i]];
        }
        m_facets       = std::move(facets);
        m_facet_labels = std::move(facet_labels);
    }

    template <std::size_t dim_>
    void Surface<dim_>::build_node(std::vector<std::size_t>& order, const std::vector<point_t>& centers, std::size_t begin, std::size_t end)
    {
        Bounds bounds;
        Bounds center_bounds;
        for (std::size_t i = begin; i < end; ++i)
        {
            for (const auto& p : points(order[i]))
            {
                bounds.add(p);
            }
            center_bounds.add(centers[order[i]]);
        }
        const std::size_t node = m_nodes.size();
        m_nodes.push_back({bounds, begin, end - begin});
        if (end - begin <= leaf_size)
        {
            return;
        }

        std::size_t axis = 0;
        for (std::size_t d = 1; d < dim; ++d)
        {
            if (center_bounds.max[d] - center_bounds.min[d] > center_bounds.max[axis] - center_bounds.min[axis])
            {
                axis = d;
            }
        }
        const std::size_t middle = begin + (end - begin) / 2;
        auto at                  = [&](std::size_t i)
        {
            return order.begin() + static_cast<std::ptrdiff_t>(i);
        };
        // The index breaks the ties: the tree is the same with every standard library.
        std::nth_element(at(begin),
                         at(middle),
                         at(end),
                         [&](std::size_t i, std::size_t j)
                         {
                             return std::pair(centers[i][axis], i) < std::pair(centers[j][axis], j);
                         });
        build_node(order, centers, begin, middle);
        m_nodes[node].first = m_nodes.size();
        m_nodes[node].count = 0;
        build_node(order, centers, middle, end);
    }

    template <std::size_t dim_>
    template <class Func>
    bool Surface<dim_>::any_facet_near(const Bounds& bounds, Func&& f) const
    {
        if (m_nodes.empty())
        {
            return false;
        }
        // The tree is balanced: its depth is below the number of bits of a facet index.
        std::array<std::size_t, std::numeric_limits<std::size_t>::digits + 1> stack;
        std::size_t size = 0;
        stack[size++]    = 0;
        while (size > 0)
        {
            const std::size_t i = stack[--size];
            const Node& node    = m_nodes[i];
            if (!node.bounds.overlaps(bounds))
            {
                continue;
            }
            if (node.count == 0)
            {
                stack[size++] = node.first;
                stack[size++] = i + 1;
                continue;
            }
            for (std::size_t facet = node.first; facet < node.first + node.count; ++facet)
            {
                if (f(facet))
                {
                    return true;
                }
            }
        }
        return false;
    }

    template <std::size_t dim_>
    auto Surface<dim_>::normal(std::size_t facet) const -> point_t
    {
        const auto p = points(facet);
        point_t n;
        if constexpr (dim == 2)
        {
            n = {p[1][1] - p[0][1], p[0][0] - p[1][0]};
        }
        else
        {
            for (std::size_t k = 0; k < 3; ++k)
            {
                const std::size_t i = (k + 1) % 3;
                const std::size_t j = (k + 2) % 3;
                n[k]                = detail::exact::minor(p[1][i], p[0][i], p[2][j], p[0][j], p[1][j], p[0][j], p[2][i], p[0][i]);
            }
        }
        detail::normalize(n);
        return n;
    }

    template <std::size_t dim_>
    auto Surface<dim_>::box() const -> Box<double, dim>
    {
        typename Box<double, dim>::point_t min_corner;
        typename Box<double, dim>::point_t max_corner;
        for (std::size_t d = 0; d < dim; ++d)
        {
            min_corner[d] = m_nodes.empty() ? 0. : m_nodes[0].bounds.min[d];
            max_corner[d] = m_nodes.empty() ? 0. : m_nodes[0].bounds.max[d];
        }
        return {min_corner, max_corner};
    }

    template <std::size_t dim_>
    double Surface<dim_>::volume() const
    {
        double sum = 0.;
        for (std::size_t i = 0; i < m_facets.size(); ++i)
        {
            // From a point of the surface, to lose no digits when it is far from the origin.
            auto p = points(i);
            for (auto& x : p)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    x[d] -= m_vertices[0][d];
                }
            }
            if constexpr (dim == 2)
            {
                sum += (p[0][0] * p[1][1] - p[0][1] * p[1][0]) / 2.;
            }
            else
            {
                for (std::size_t k = 0; k < 3; ++k)
                {
                    const std::size_t a = (k + 1) % 3;
                    const std::size_t b = (k + 2) % 3;
                    sum += p[0][k] * (p[1][a] * p[2][b] - p[1][b] * p[2][a]) / 6.;
                }
            }
        }
        return sum;
    }

    template <std::size_t dim_>
    void Surface<dim_>::hits(const point_t& from, const point_t& to, std::vector<Hit>& hits) const
    {
        hits.clear();
        const point_t p = checked(from);
        const point_t q = checked(to);
        Bounds bounds;
        bounds.add(p);
        bounds.add(q);
        any_facet_near(bounds,
                       [&](std::size_t facet)
                       {
                           const auto f     = points(facet);
                           const int side_p = detail::exact::side_of_facet(f, p);
                           const int side_q = detail::exact::side_of_facet(f, q);
                           if (side_p * side_q < 0 && detail::exact::line_meets_facet(f, p, q))
                           {
                               hits.push_back({detail::exact::position_on_segment(f, p, q), facet, side_p < 0});
                           }
                           return false;
                       });
        std::sort(hits.begin(),
                  hits.end(),
                  [](const Hit& a, const Hit& b)
                  {
                      return std::pair(a.t, a.facet) < std::pair(b.t, b.facet);
                  });
    }

    // The balance of the facets crossed on the way to a point outside.
    template <std::size_t dim_>
    int Surface<dim_>::winding_number(const point_t& point) const
    {
        const point_t p = checked(point);
        if (m_nodes.empty() || p[0] > m_nodes[0].bounds.max[0])
        {
            return 0;
        }
        const double right = m_nodes[0].bounds.max[0];
        point_t q          = p;
        q[0] = std::max(right + (right - m_nodes[0].bounds.min[0]), std::nextafter(right, std::numeric_limits<double>::max()));
        Bounds bounds;
        bounds.add(p);
        bounds.add(q);
        int winding = 0;
        any_facet_near(bounds,
                       [&](std::size_t facet)
                       {
                           const auto f     = points(facet);
                           const int side_p = detail::exact::side_of_facet(f, p);
                           if (side_p * detail::exact::side_of_facet(f, q) < 0 && detail::exact::line_meets_facet(f, p, q))
                           {
                               winding -= side_p;
                           }
                           return false;
                       });
        return winding;
    }

    template <std::size_t dim_>
    bool Surface<dim_>::meets(const point_t& min_corner, const point_t& max_corner) const
    {
        Bounds bounds;
        bounds.add(min_corner);
        bounds.add(max_corner);
        point_t center;
        point_t half_length;
        for (std::size_t d = 0; d < dim; ++d)
        {
            center[d]      = 0.5 * (min_corner[d] + max_corner[d]);
            half_length[d] = 0.5 * (max_corner[d] - min_corner[d]);
        }
        return any_facet_near(bounds,
                              [&](std::size_t facet)
                              {
                                  return facet_meets_box(points(facet), center, half_length);
                              });
    }

    // Two convex shapes are apart when a plane separates them. It is enough to try the normals of their faces
    // and, in 3D, the cross products of their edges.
    template <std::size_t dim_>
    bool Surface<dim_>::facet_meets_box(const facet_points_t& facet, const point_t& center, const point_t& half_length)
    {
        facet_points_t p = facet;
        for (auto& x : p)
        {
            for (std::size_t d = 0; d < dim; ++d)
            {
                x[d] -= center[d];
            }
        }
        auto separates = [&](const point_t& axis)
        {
            double min    = std::numeric_limits<double>::max();
            double max    = std::numeric_limits<double>::lowest();
            double radius = 0.;
            for (const auto& x : p)
            {
                const double projected = std::inner_product(x.begin(), x.end(), axis.begin(), 0.);
                min                    = std::min(min, projected);
                max                    = std::max(max, projected);
            }
            for (std::size_t d = 0; d < dim; ++d)
            {
                radius += half_length[d] * std::abs(axis[d]);
            }
            return min > radius || max < -radius;
        };

        for (std::size_t d = 0; d < dim; ++d)
        {
            point_t axis{};
            axis[d] = 1.;
            if (separates(axis))
            {
                return false;
            }
        }
        if constexpr (dim == 2)
        {
            return !separates({p[1][1] - p[0][1], p[0][0] - p[1][0]});
        }
        else
        {
            auto cross = [](const point_t& u, const point_t& v) -> point_t
            {
                return {u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]};
            };
            std::array<point_t, 3> edges;
            for (std::size_t k = 0; k < 3; ++k)
            {
                for (std::size_t d = 0; d < 3; ++d)
                {
                    edges[k][d] = p[(k + 1) % 3][d] - p[k][d];
                }
            }
            if (separates(cross(edges[0], edges[1])))
            {
                return false;
            }
            auto separates_along = [&](const point_t& edge)
            {
                return separates(cross({1., 0., 0.}, edge)) || separates(cross({0., 1., 0.}, edge)) || separates(cross({0., 0., 1.}, edge));
            };
            return std::none_of(edges.begin(), edges.end(), separates_along);
        }
    }
}
