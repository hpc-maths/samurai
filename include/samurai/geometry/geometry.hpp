// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <limits>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../box.hpp"
#include "surface.hpp"

namespace samurai
{
    /// A point where a segment enters or leaves a geometry.
    template <std::size_t dim>
    struct Crossing
    {
        double t;                                  ///< position on the segment: 0 at its first end, 1 at its last end
        typename Box<double, dim>::point_t normal; ///< unit normal of the boundary, out of the geometry
        std::size_t label;                         ///< part of the boundary, an index for the geometry that gave the crossing
        bool enters;                               ///< the segment goes into the geometry
    };

    namespace detail
    {
        /// The coordinates of a point, for the messages.
        template <class Point>
        std::string to_text(const Point& p)
        {
            std::ostringstream text;
            for (std::size_t d = 0; d < p.size(); ++d)
            {
                text << (d > 0 ? ", " : "(") << p[d];
            }
            text << ")";
            return text.str();
        }

        template <class Point>
        bool is_finite(const Point& p)
        {
            return std::all_of(p.begin(),
                               p.end(),
                               [](double x)
                               {
                                   return std::isfinite(x);
                               });
        }

        /// Of a point with finite coordinates.
        template <class Point>
        double largest_coordinate(const Point& p)
        {
            double largest = 0.;
            for (const double x : p)
            {
                largest = std::max(largest, std::abs(x));
            }
            return largest;
        }

        template <std::size_t dim>
        struct GeometryNode
        {
            using box_t       = Box<double, dim>;
            using point_t     = typename box_t::point_t;
            using crossings_t = std::vector<Crossing<dim>>;

            GeometryNode(const box_t& b, std::vector<LabelNames> names)
                : box(b)
                , labels(std::move(names))
                , magnitude(std::max(largest_coordinate(b.min_corner()), largest_coordinate(b.max_corner())))
            {
            }

            virtual ~GeometryNode()                      = default;
            GeometryNode(const GeometryNode&)            = delete;
            GeometryNode& operator=(const GeometryNode&) = delete;
            GeometryNode(GeometryNode&&)                 = delete;
            GeometryNode& operator=(GeometryNode&&)      = delete;

            virtual bool contains(const point_t& p) const = 0;
            /// Appends the crossings of the segment from p to q, by increasing t. They alternate between
            /// entering and leaving, and agree with contains(p) and contains(q).
            virtual void crossings(const point_t& p, const point_t& q, crossings_t& out) const = 0;

            box_t box;
            std::vector<LabelNames> labels;
            /// The largest coordinate met while computing in this geometry: it gives the size of the rounding errors.
            double magnitude;
        };

        template <std::size_t dim>
        using geometry_ptr = std::shared_ptr<const GeometryNode<dim>>;

        /// Points the normal of a crossing out of the geometry, whatever its sign was.
        template <std::size_t dim, class Point>
        void orient_normal(Crossing<dim>& crossing, const Point& p, const Point& q)
        {
            double along = 0.;
            for (std::size_t d = 0; d < dim; ++d)
            {
                along += crossing.normal[d] * (q[d] - p[d]);
            }
            if (crossing.enters ? along > 0. : along < 0.)
            {
                crossing.normal *= -1.;
            }
        }

        /**
         * Tells whether two crossings of the segment from p to q are at the same position.
         *
         * The vertices of a face shared by two bodies are rounded, and each body may cut this face into its own
         * facets or be moved: the two boundaries are then apart by a few roundings of the coordinates. Only such a
         * gap is ignored, measured along the normal, so a segment almost parallel to the face gets the same answer.
         */
        template <std::size_t dim>
        class SamePosition
        {
          public:

            using point_t = typename Box<double, dim>::point_t;

            SamePosition(const point_t& p, const point_t& q, double magnitude)
                : m_gap(64. * std::numeric_limits<double>::epsilon()
                        * std::max(magnitude, std::max(largest_coordinate(p), largest_coordinate(q))))
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    m_direction[d] = q[d] - p[d];
                }
            }

            /// The positions s <= t are those of boundaries with the normals n and m.
            template <class Normal>
            bool operator()(double s, const Normal& n, double t, const Normal& m) const
            {
                return t - s <= position_error || ((t - s) * speed(n) <= m_gap && (t - s) * speed(m) <= m_gap);
            }

          private:

            /// Largest difference between two computed positions that are the same: twice the error of
            /// `position_on_segment()`, which is larger than that of a function.
            static constexpr double position_error = 4e-12;

            template <class Normal>
            double speed(const Normal& n) const
            {
                double along = 0.;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    along += m_direction[d] * n[d];
                }
                return std::abs(along);
            }

            double m_gap;
            point_t m_direction;
        };

        template <std::size_t dim>
        struct SurfaceGeometry final : GeometryNode<dim>
        {
            using base_t      = GeometryNode<dim>;
            using point_t     = typename base_t::point_t;
            using crossings_t = typename base_t::crossings_t;
            using surface_t   = Surface<dim>;

            explicit SurfaceGeometry(surface_t s)
                : base_t(s.box(), s.labels())
                , surface(std::move(s))
            {
            }

            static typename surface_t::point_t to_array(const point_t& p)
            {
                typename surface_t::point_t a;
                std::copy(p.begin(), p.end(), a.begin());
                return a;
            }

            bool contains(const point_t& p) const override
            {
                return surface.contains(to_array(p));
            }

            void crossings(const point_t& p, const point_t& q, crossings_t& out) const override
            {
                std::vector<typename surface_t::Hit> hits;
                surface.hits(to_array(p), to_array(q), hits);
                if (hits.empty())
                {
                    return;
                }
                // Where bodies overlap, only the winding number tells which facets bound the geometry.
                int winding = surface.winding_number(to_array(p));
                const SamePosition<dim> same_position(p, q, this->magnitude);
                for (auto begin = hits.begin(); begin != hits.end();)
                {
                    const bool was_inside = winding != 0;
                    winding += begin->outwards ? -1 : 1;
                    auto end = begin + 1;
                    for (; end != hits.end() && same_position(begin->t, surface.normal(begin->facet), end->t, surface.normal(end->facet));
                         ++end)
                    {
                        winding += end->outwards ? -1 : 1;
                    }
                    const bool is_inside = winding != 0;
                    if (was_inside != is_inside)
                    {
                        // Among the facets at this position, one that goes the way of the crossing.
                        auto hit = std::find_if(begin,
                                                end,
                                                [&](const auto& h)
                                                {
                                                    return h.outwards == was_inside;
                                                });
                        hit      = hit == end ? begin : hit;
                        Crossing<dim> crossing;
                        crossing.t      = hit->t;
                        crossing.label  = surface.facet_label(hit->facet);
                        crossing.enters = is_inside;
                        const auto n    = surface.normal(hit->facet);
                        std::copy(n.begin(), n.end(), crossing.normal.begin());
                        orient_normal(crossing, p, q);
                        out.push_back(crossing);
                    }
                    begin = end;
                }
            }

            surface_t surface;
        };

        template <std::size_t dim>
        struct LevelSetGeometry final : GeometryNode<dim>
        {
            using base_t      = GeometryNode<dim>;
            using point_t     = typename base_t::point_t;
            using crossings_t = typename base_t::crossings_t;
            using function_t  = std::function<double(const point_t&)>;
            using gradient_t  = std::function<point_t(const point_t&)>;

            LevelSetGeometry(function_t function, const typename base_t::box_t& b, gradient_t gradient)
                : base_t(b, {LabelNames{}})
                , phi(std::move(function))
                , gradient_of_phi(std::move(gradient))
            {
            }

            bool contains(const point_t& p) const override
            {
                return phi(p) < 0.;
            }

            void crossings(const point_t& p, const point_t& q, crossings_t& out) const override
            {
                const bool starts_inside = contains(p);
                if (starts_inside == contains(q))
                {
                    return;
                }
                auto at = [&](double t)
                {
                    point_t x;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        x[d] = p[d] + t * (q[d] - p[d]);
                    }
                    return x;
                };
                double low  = 0.;
                double high = 1.;
                for (std::size_t i = 0; i < nb_bisections; ++i)
                {
                    const double middle                                  = 0.5 * (low + high);
                    (contains(at(middle)) == starts_inside ? low : high) = middle;
                }

                Crossing<dim> crossing;
                crossing.t      = 0.5 * (low + high);
                crossing.label  = 0;
                crossing.enters = !starts_inside;

                const point_t x = at(crossing.t);
                crossing.normal = gradient_of_phi ? gradient_of_phi(x) : differences(x, p, q);
                if (!normalize(crossing.normal))
                {
                    throw std::runtime_error("samurai::Geometry::crossings: the normal at " + to_text(x) + " could not be determined from "
                                             + (gradient_of_phi ? "the gradient given to the constructor, which is zero or not finite there."
                                                                : "finite differences of the function, which are zero or not finite there. "
                                                                  "Give its gradient to the constructor."));
                }
                orient_normal(crossing, p, q);
                out.push_back(crossing);
            }

            /// Differences of phi around x, with a step that is small for the segment and for the geometry, but
            /// large for the rounding of x.
            point_t differences(const point_t& x, const point_t& p, const point_t& q) const
            {
                double segment_length = 0.;
                double box_length     = 0.;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    segment_length = std::max(segment_length, std::abs(q[d] - p[d]));
                    box_length     = std::max(box_length, this->box.max_corner()[d] - this->box.min_corner()[d]);
                }
                const double length = box_length > 0. ? std::min(segment_length, box_length) : segment_length;
                const double step   = std::max(1e-5 * length, 1e-10 * largest_coordinate(x));
                point_t difference;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    point_t before = x;
                    point_t after  = x;
                    before[d] -= step;
                    after[d] += step;
                    difference[d] = phi(after) - phi(before);
                }
                return difference;
            }

            /// The position on a segment is known up to 2^-46 of its length, about 1.4e-14.
            static constexpr std::size_t nb_bisections = 45;

            function_t phi;
            gradient_t gradient_of_phi;
        };

        enum class GeometryOperation
        {
            join,
            intersect,
            subtract
        };

        template <std::size_t dim>
        struct CombinedGeometry final : GeometryNode<dim>
        {
            using base_t      = GeometryNode<dim>;
            using box_t       = typename base_t::box_t;
            using point_t     = typename base_t::point_t;
            using crossings_t = typename base_t::crossings_t;

            CombinedGeometry(GeometryOperation op, geometry_ptr<dim> a, geometry_ptr<dim> b)
                : base_t(op == GeometryOperation::join ? around(a->box, b->box) : a->box, a->labels)
                , operation(op)
                , first(std::move(a))
                , second(std::move(b))
            {
                this->labels.insert(this->labels.end(), second->labels.begin(), second->labels.end());
                this->magnitude = std::max(first->magnitude, second->magnitude);
            }

            static box_t around(const box_t& a, const box_t& b)
            {
                box_t box = a;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    box.min_corner()[d] = std::min(a.min_corner()[d], b.min_corner()[d]);
                    box.max_corner()[d] = std::max(a.max_corner()[d], b.max_corner()[d]);
                }
                return box;
            }

            bool combine(bool in_first, bool in_second) const
            {
                switch (operation)
                {
                    case GeometryOperation::join:
                        return in_first || in_second;
                    case GeometryOperation::intersect:
                        return in_first && in_second;
                    default:
                        return in_first && !in_second;
                }
            }

            bool contains(const point_t& p) const override
            {
                return combine(first->contains(p), second->contains(p));
            }

            void crossings(const point_t& p, const point_t& q, crossings_t& out) const override
            {
                crossings_t of_first;
                crossings_t of_second;
                first->crossings(p, q, of_first);
                second->crossings(p, q, of_second);
                if (of_first.empty() && of_second.empty())
                {
                    return;
                }
                bool in_first  = of_first.empty() ? first->contains(p) : !of_first.front().enters;
                bool in_second = of_second.empty() ? second->contains(p) : !of_second.front().enters;

                const SamePosition<dim> same_position(p, q, this->magnitude);
                auto a = of_first.begin();
                auto b = of_second.begin();
                while (a != of_first.end() || b != of_second.end())
                {
                    // All the crossings at the same position count as one: nothing separates two bodies that
                    // share a face.
                    const bool was_in_first          = in_first;
                    const bool was_inside            = combine(in_first, in_second);
                    const bool starts_with_first     = b == of_second.end() || (a != of_first.end() && a->t <= b->t);
                    const Crossing<dim>& start       = starts_with_first ? *a : *b;
                    const Crossing<dim>* from_first  = nullptr;
                    const Crossing<dim>* from_second = nullptr;
                    for (; a != of_first.end() && same_position(start.t, start.normal, a->t, a->normal); ++a)
                    {
                        in_first   = a->enters;
                        from_first = &*a;
                    }
                    for (; b != of_second.end() && same_position(start.t, start.normal, b->t, b->normal); ++b)
                    {
                        in_second   = b->enters;
                        from_second = &*b;
                    }
                    const bool is_inside = combine(in_first, in_second);
                    if (was_inside != is_inside)
                    {
                        const bool is_first    = in_first != was_in_first;
                        Crossing<dim> crossing = is_first ? *from_first : *from_second;
                        crossing.label += is_first ? 0 : first->labels.size();
                        crossing.enters = is_inside;
                        orient_normal(crossing, p, q);
                        out.push_back(crossing);
                    }
                }
            }

            GeometryOperation operation;
            geometry_ptr<dim> first;
            geometry_ptr<dim> second;
        };

        /// The geometry `base` moved by x -> scale * rotation x + translation.
        template <std::size_t dim>
        struct MovedGeometry final : GeometryNode<dim>
        {
            using base_t      = GeometryNode<dim>;
            using box_t       = typename base_t::box_t;
            using point_t     = typename base_t::point_t;
            using crossings_t = typename base_t::crossings_t;
            using matrix_t    = std::array<std::array<double, dim>, dim>;

            MovedGeometry(geometry_ptr<dim> b, const matrix_t& r, double s, const point_t& t)
                : base_t(b->box, b->labels)
                , base(std::move(b))
                , rotation(r)
                , scale(s)
                , translation(t)
            {
                // The box of the moved box: its center moves, and its half lengths add up.
                const auto& box = base->box;
                for (std::size_t i = 0; i < dim; ++i)
                {
                    double center = translation[i];
                    double half   = 0.;
                    for (std::size_t j = 0; j < dim; ++j)
                    {
                        center += scale * rotation[i][j] * 0.5 * (box.min_corner()[j] + box.max_corner()[j]);
                        half += scale * std::abs(rotation[i][j]) * 0.5 * (box.max_corner()[j] - box.min_corner()[j]);
                    }
                    this->box.min_corner()[i] = center - half;
                    this->box.max_corner()[i] = center + half;
                }
                this->magnitude = std::max({scale * base->magnitude,
                                            largest_coordinate(translation),
                                            largest_coordinate(this->box.min_corner()),
                                            largest_coordinate(this->box.max_corner())});
            }

            point_t back(const point_t& p) const
            {
                point_t x;
                for (std::size_t j = 0; j < dim; ++j)
                {
                    x[j] = 0.;
                    for (std::size_t i = 0; i < dim; ++i)
                    {
                        x[j] += rotation[i][j] * (p[i] - translation[i]);
                    }
                    x[j] /= scale;
                }
                return x;
            }

            bool contains(const point_t& p) const override
            {
                return base->contains(back(p));
            }

            void crossings(const point_t& p, const point_t& q, crossings_t& out) const override
            {
                const std::size_t begin = out.size();
                base->crossings(back(p), back(q), out);
                for (std::size_t c = begin; c < out.size(); ++c)
                {
                    const point_t normal = out[c].normal;
                    for (std::size_t i = 0; i < dim; ++i)
                    {
                        out[c].normal[i] = 0.;
                        for (std::size_t j = 0; j < dim; ++j)
                        {
                            out[c].normal[i] += rotation[i][j] * normal[j];
                        }
                    }
                }
            }

            geometry_ptr<dim> base;
            matrix_t rotation;
            double scale;
            point_t translation;
        };

        /// Adds a name to every label.
        template <std::size_t dim>
        struct NamedGeometry final : GeometryNode<dim>
        {
            using base_t      = GeometryNode<dim>;
            using point_t     = typename base_t::point_t;
            using crossings_t = typename base_t::crossings_t;

            NamedGeometry(geometry_ptr<dim> b, const std::string& name)
                : base_t(b->box, b->labels)
                , base(std::move(b))
            {
                this->magnitude = base->magnitude;
                for (auto& names : this->labels)
                {
                    names.push_back(name);
                }
            }

            bool contains(const point_t& p) const override
            {
                return base->contains(p);
            }

            void crossings(const point_t& p, const point_t& q, crossings_t& out) const override
            {
                base->crossings(p, q, out);
            }

            geometry_ptr<dim> base;
        };

        /// Gives a name to the crossings that satisfy a condition. The label l of `base` becomes l where the
        /// condition is false and l + base->labels.size() where it is true.
        template <std::size_t dim>
        struct LabelledGeometry final : GeometryNode<dim>
        {
            using base_t      = GeometryNode<dim>;
            using point_t     = typename base_t::point_t;
            using crossings_t = typename base_t::crossings_t;
            using condition_t = std::function<bool(const point_t&, const point_t&)>;

            LabelledGeometry(geometry_ptr<dim> b, const std::string& name, condition_t c)
                : base_t(b->box, b->labels)
                , base(std::move(b))
                , condition(std::move(c))
            {
                this->magnitude = base->magnitude;
                for (auto names : base->labels)
                {
                    names.push_back(name);
                    this->labels.push_back(std::move(names));
                }
            }

            bool contains(const point_t& p) const override
            {
                return base->contains(p);
            }

            void crossings(const point_t& p, const point_t& q, crossings_t& out) const override
            {
                const std::size_t begin = out.size();
                base->crossings(p, q, out);
                for (std::size_t c = begin; c < out.size(); ++c)
                {
                    point_t x;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        x[d] = p[d] + out[c].t * (q[d] - p[d]);
                    }
                    if (condition(x, out[c].normal))
                    {
                        out[c].label += base->labels.size();
                    }
                }
            }

            geometry_ptr<dim> base;
            condition_t condition;
        };
    }

    /**
     * The shape of a solid body, from a surface, from a function, or from other geometries.
     *
     * It answers two questions, on which the boundary conditions on an obstacle rest: is a point inside, and
     * where does a segment cross the boundary, with which normal and which label.
     *
     * The two answers always agree: a segment whose ends are on different sides has an odd number of
     * crossings, otherwise an even number. They only depend on the coordinates of the points, so every MPI
     * rank finds the same without communication.
     *
     * No boundary is seen on a face shared by two bodies, even when each one cuts it into its own facets or is
     * moved: a gap below 64 roundings of the largest coordinate (1.4e-14 times this coordinate), or below 4e-12 of
     * the length of the segment, is ignored. A wider gap has its two crossings.
     *
     * A geometry is a value: it is cheap to copy, and the operations return a new one.
     *
     * @tparam dim_ 2 or 3 when built from a surface, any dimension otherwise
     */
    template <std::size_t dim_>
    class Geometry
    {
      public:

        static constexpr std::size_t dim = dim_;
        using box_t                      = Box<double, dim>;
        using point_t                    = typename box_t::point_t;
        using crossing_t                 = Crossing<dim>;
        /// Condition on a point of the boundary and on the outward normal at this point.
        using condition_t = std::function<bool(const point_t&, const point_t&)>;

        /// The inside of a surface.
        Geometry(Surface<dim> surface) // cppcheck-suppress noExplicitConstructor
            : m_node(std::make_shared<detail::SurfaceGeometry<dim>>(std::move(surface)))
        {
        }

        /**
         * The points where a function is negative.
         *
         * A segment has one crossing when its ends are on different sides, and none otherwise: it does not see a
         * part of the body that it goes in and out of. The position of the crossing is known up to 1.4e-14 of the
         * length of the segment.
         *
         * @param phi the function, continuous near its zeros, such as a signed distance
         * @param box a box that holds the points where phi is negative
         * @param gradient the gradient of phi, of any length, which gives the normals. Without it, they come from
         *        differences phi(x + h) - phi(x - h) in each direction, where h is the larger of 1e-5 L and
         *        1e-10 X: L is the largest length of the segment or of the box, whichever is smaller, and X the
         *        largest coordinate of x. The normal then ignores the details smaller than h, which 1e-10 X makes
         *        larger for a small body far from the origin.
         * @throws std::invalid_argument if the box is not finite
         */
        Geometry(std::function<double(const point_t&)> phi, const box_t& box, std::function<point_t(const point_t&)> gradient = nullptr)
            : m_node(std::make_shared<detail::LevelSetGeometry<dim>>(std::move(phi), box, std::move(gradient)))
        {
            if (!detail::is_finite(box.min_corner()) || !detail::is_finite(box.max_corner()))
            {
                throw std::invalid_argument("samurai::Geometry: the box from " + detail::to_text(box.min_corner()) + " to "
                                            + detail::to_text(box.max_corner()) + " is not finite.");
            }
        }

        /// Whether a point is inside. A point on the boundary of a surface is on the side given by the shift
        /// described in `exact_predicates.hpp`; a point where a function is zero is outside.
        bool contains(const point_t& p) const
        {
            return m_node->contains(p);
        }

        /// Replaces `out` by the crossings of the segment from p to q, by increasing t. The segment from q to p
        /// has the same crossings, in reverse order.
        /// @throws std::runtime_error if the normal of a function cannot be determined (see the constructor)
        /// @throws std::invalid_argument if a point is out of the range of a surface (see `Surface::max_coordinate`)
        void crossings(const point_t& p, const point_t& q, std::vector<crossing_t>& out) const
        {
            out.clear();
            if (!std::lexicographical_compare(q.begin(), q.end(), p.begin(), p.end()))
            {
                m_node->crossings(p, q, out);
                return;
            }
            // Always computed in the same direction, so that both ends of a link see the same boundary.
            m_node->crossings(q, p, out);
            std::reverse(out.begin(), out.end());
            for (auto& crossing : out)
            {
                crossing.t      = 1. - crossing.t;
                crossing.enters = !crossing.enters;
            }
        }

        /// The crossings of the segment from p to q, by increasing t.
        /// @throws std::runtime_error if the normal of a function cannot be determined (see the constructor)
        /// @throws std::invalid_argument if a point is out of the range of a surface (see `Surface::max_coordinate`)
        std::vector<crossing_t> crossings(const point_t& p, const point_t& q) const
        {
            std::vector<crossing_t> out;
            crossings(p, q, out);
            return out;
        }

        /// A box that holds the geometry, not always the smallest one.
        const box_t& box() const
        {
            return m_node->box;
        }

        /// Number of labels. The labels of this geometry are below this number; those of another geometry, even
        /// one this geometry was made from, have no meaning here.
        std::size_t nb_labels() const
        {
            return m_node->labels.size();
        }

        /// The names of the part of the boundary that has this label.
        /// @throws std::out_of_range if the label is not below `nb_labels()`
        const LabelNames& label_names(std::size_t label) const
        {
            return m_node->labels.at(label);
        }

        /// The labels that have a name, by increasing order. Empty when no part of the boundary has it.
        std::vector<std::size_t> labels(const std::string& name) const
        {
            std::vector<std::size_t> found;
            for (std::size_t label = 0; label < nb_labels(); ++label)
            {
                const auto& names = label_names(label);
                if (std::find(names.begin(), names.end(), name) != names.end())
                {
                    found.push_back(label);
                }
            }
            return found;
        }

        /// The same geometry, with one more name on its whole boundary.
        Geometry named(const std::string& name) const
        {
            return Geometry(std::make_shared<detail::NamedGeometry<dim>>(m_node, name));
        }

        /// The same geometry, with one more name where `condition(point, normal)` is true. Each call doubles
        /// `nb_labels()`, as a part may satisfy any of the conditions.
        Geometry label(const std::string& name, condition_t condition) const
        {
            return Geometry(std::make_shared<detail::LabelledGeometry<dim>>(m_node, name, std::move(condition)));
        }

        /// Moved by a vector.
        /// @throws std::invalid_argument if the vector, or the moved box, is not finite
        Geometry translated(const point_t& translation) const
        {
            return moved(identity(), 1., translation);
        }

        /// Scaled from the origin, by a positive factor.
        /// @throws std::invalid_argument if the factor is not positive and finite, or if the scaled box is not finite
        Geometry scaled(double factor) const
        {
            if (!(factor > 0. && std::isfinite(factor)))
            {
                throw std::invalid_argument("samurai::Geometry::scaled: the factor is " + detail::to_text(std::array{factor})
                                            + ", it must be positive and finite.");
            }
            return moved(identity(), factor, zero());
        }

        /// Rotated counterclockwise around the origin, by an angle in radians.
        /// @throws std::invalid_argument if the angle is not finite
        Geometry rotated(double angle) const
            requires(dim_ == 2)
        {
            check_angle(angle);
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            return moved(
                {
                    {{c, -s}, {s, c}}
            },
                1.,
                zero());
        }

        /// Rotated around an axis through the origin, by an angle in radians, counterclockwise when the axis
        /// points to the viewer.
        /// @throws std::invalid_argument if the angle is not finite, or if the axis is zero or not finite
        Geometry rotated(double angle, const point_t& axis) const
            requires(dim_ == 3)
        {
            check_angle(angle);
            point_t u = axis;
            if (!detail::normalize(u))
            {
                throw std::invalid_argument("samurai::Geometry::rotated: the axis is " + detail::to_text(axis)
                                            + ", it must be finite and not zero.");
            }
            const double c = std::cos(angle);
            const double s = std::sin(angle);
            typename detail::MovedGeometry<dim>::matrix_t r;
            for (std::size_t i = 0; i < 3; ++i)
            {
                const std::size_t j = (i + 1) % 3;
                const std::size_t k = (i + 2) % 3;
                r[i][i]             = c + (1. - c) * u[i] * u[i];
                r[i][j]             = (1. - c) * u[i] * u[j] - s * u[k];
                r[i][k]             = (1. - c) * u[i] * u[k] + s * u[j];
            }
            return moved(r, 1., zero());
        }

        /// The union of two geometries.
        friend Geometry operator|(const Geometry& a, const Geometry& b)
        {
            return combined(detail::GeometryOperation::join, a, b);
        }

        /// The intersection of two geometries.
        friend Geometry operator&(const Geometry& a, const Geometry& b)
        {
            return combined(detail::GeometryOperation::intersect, a, b);
        }

        /// The points of a that are not in b.
        friend Geometry operator-(const Geometry& a, const Geometry& b)
        {
            return combined(detail::GeometryOperation::subtract, a, b);
        }

      private:

        using matrix_t = typename detail::MovedGeometry<dim>::matrix_t;

        explicit Geometry(detail::geometry_ptr<dim> node)
            : m_node(std::move(node))
        {
        }

        static Geometry combined(detail::GeometryOperation operation, const Geometry& a, const Geometry& b)
        {
            return Geometry(std::make_shared<detail::CombinedGeometry<dim>>(operation, a.m_node, b.m_node));
        }

        Geometry moved(const matrix_t& rotation, double scale, const point_t& translation) const
        {
            Geometry result(std::make_shared<detail::MovedGeometry<dim>>(m_node, rotation, scale, translation));
            const auto& moved_box = result.box();
            if (!detail::is_finite(translation) || !detail::is_finite(moved_box.min_corner()) || !detail::is_finite(moved_box.max_corner()))
            {
                throw std::invalid_argument("samurai::Geometry: a translation by " + detail::to_text(translation) + " and a scaling by "
                                            + detail::to_text(std::array{scale}) + " give a box from "
                                            + detail::to_text(moved_box.min_corner()) + " to " + detail::to_text(moved_box.max_corner())
                                            + ", which is not finite.");
            }
            return result;
        }

        static void check_angle(double angle)
        {
            if (!std::isfinite(angle))
            {
                throw std::invalid_argument("samurai::Geometry::rotated: the angle is " + detail::to_text(std::array{angle})
                                            + ", it must be finite.");
            }
        }

        static matrix_t identity()
        {
            matrix_t m{};
            for (std::size_t d = 0; d < dim; ++d)
            {
                m[d][d] = 1.;
            }
            return m;
        }

        static point_t zero()
        {
            point_t p;
            p.fill(0.);
            return p;
        }

        detail::geometry_ptr<dim> m_node;
    };
}
