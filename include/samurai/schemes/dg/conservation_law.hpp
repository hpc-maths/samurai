// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "../../algorithm.hpp"
#include "../../interface.hpp"
#include "multiresolution.hpp"

// The discontinuous Galerkin space operator for a scalar conservation law on an adapted mesh.
namespace samurai::dg
{
    /**
     * The law du/dt + div f(x, u) = 0. A law gives, as std::array<double, dim>:
     * - flux(x, u): the flux f(x, u);
     * - speed(x, u): |df_d/du|(x, u) for each direction d, for the Rusanov flux and the time step.
     */
    template <class Law, std::size_t dim>
    concept conservation_law = requires(const Law& law, const std::array<double, dim>& x, double u) {
        { law.flux(x, u) } -> std::same_as<std::array<double, dim>>;
        { law.speed(x, u) } -> std::same_as<std::array<double, dim>>;
    };

    /**
     * L(u) = -div f(u), in the space of the piecewise Q_p functions, with the Rusanov flux.
     *
     * The scheme runs on the cells of every level. At a level jump, the flux is computed on the faces of
     * the fine cells, where the ghost on the coarse side is the exact restriction of the coarse
     * polynomial: no interpolation takes place. The coarse cell receives the same flux, tested on its
     * own basis, so the scheme is conservative.
     */
    template <std::size_t degree, std::size_t dim, class Law>
        requires conservation_law<Law, dim>
    class DGOperator
    {
      public:

        using point_t = std::array<double, dim>;
        /// The state outside the domain at a point x of the boundary, where the inner trace is u.
        using exterior_t = std::function<double(const point_t& x, double u)>;

        static constexpr std::size_t n  = n_modes<dim, degree>;
        static constexpr std::size_t nq = Basis<degree>::nq;

        explicit DGOperator(Law law)
            : m_law(std::move(law))
        {
        }

        /// Needed on a domain that is not periodic in every direction.
        DGOperator& exterior_value(exterior_t f)
        {
            m_exterior = std::move(f);
            return *this;
        }

        const Law& law() const
        {
            return m_law;
        }

        /// residual = L(u) on the cells. Updates the ghosts of u.
        template <class Field>
            requires dg_field<degree, Field>
        void operator()(Field& residual, Field& u) const
        {
            static_assert(Field::dim == dim);
            update_ghosts<degree>(u);
            ScopedTimer timer("dg operator");
            residual.fill(0.);
            const auto& mesh = u.mesh();
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              add_volume_term(cell, u.data() + offset(cell), residual.data() + offset(cell));
                          });
            add_face_terms<0>(mesh, residual, u);
        }

        /// The largest sum over the directions of |df_d/du| / (length of the finest cells), over the
        /// quadrature points of the cells: a stable time step is C / (this value) with C about 1 / (2 p + 1).
        template <class Field>
            requires dg_field<degree, Field>
        double inverse_time_scale(const Field& u) const
        {
            double max = 0.;
            for_each_cell(u.mesh(),
                          [&](const auto& cell)
                          {
                              std::array<double, ipow(nq, dim)> values;
                              values_at_quadrature_points(u.data() + offset(cell), values);
                              for (std::size_t q = 0; q < values.size(); ++q)
                              {
                                  const auto speed = m_law.speed(quadrature_point(cell, q), values[q]);
                                  max              = std::max(max, std::accumulate(speed.begin(), speed.end(), 0.));
                              }
                          });
#ifdef SAMURAI_WITH_MPI
            max = mpi::all_reduce(mpi::communicator(), max, mpi::maximum<double>());
#endif
            return max / u.mesh().cell_length(u.mesh().max_level());
        }

      private:

        static constexpr std::size_t n_face_points = ipow(nq, dim - 1);
        using matrices_t                           = std::array<const double*, dim>;
        using face_values_t                        = std::array<double, n_face_points>;

        template <class Cell>
        static std::size_t offset(const Cell& cell)
        {
            return static_cast<std::size_t>(cell.index) * n;
        }

        static matrices_t same_matrix(const double* matrix)
        {
            matrices_t matrices;
            matrices.fill(matrix);
            return matrices;
        }

        static void values_at_quadrature_points(const double* u, std::array<double, ipow(nq, dim)>& values)
        {
            apply_tensor<degree + 1, nq>(same_matrix(Basis<degree>::get().phi.data()), u, values.data());
        }

        template <class Cell>
        static point_t quadrature_point(const Cell& cell, std::size_t q)
        {
            const auto& points = Basis<degree>::get().quadrature.points;
            point_t x;
            for (std::size_t d = 0; d < dim; ++d, q /= nq)
            {
                x[d] = cell.corner(d) + cell.length * points[q % nq];
            }
            return x;
        }

        /// The point q of the face of the cell orthogonal to the direction d, lower (0) or upper (1).
        template <std::size_t d, class Cell>
        static point_t face_point(const Cell& cell, std::size_t side, std::size_t q)
        {
            const auto& points = Basis<degree>::get().quadrature.points;
            point_t x;
            for (std::size_t e = 0; e < dim; ++e)
            {
                if (e == d)
                {
                    x[e] = cell.corner(e) + static_cast<double>(side) * cell.length;
                }
                else
                {
                    x[e] = cell.corner(e) + cell.length * points[q % nq];
                    q /= nq;
                }
            }
            return x;
        }

        template <class Cell>
        void add_volume_term(const Cell& cell, const double* u, double* residual) const
        {
            const auto& basis              = Basis<degree>::get();
            constexpr std::size_t n_points = ipow(nq, dim);

            std::array<double, n_points> values;
            values_at_quadrature_points(u, values);
            std::array<std::array<double, n_points>, dim> fluxes;
            for (std::size_t q = 0; q < n_points; ++q)
            {
                const auto f = m_law.flux(quadrature_point(cell, q), values[q]);
                for (std::size_t d = 0; d < dim; ++d)
                {
                    fluxes[d][q] = f[d];
                }
            }

            const double scale = 1. / cell.length;
            for (std::size_t d = 0; d < dim; ++d)
            {
                auto matrices = same_matrix(basis.phi_w.data());
                matrices[d]   = basis.dphi_w.data();
                std::array<double, n> part;
                apply_tensor<nq, degree + 1>(matrices, fluxes[d].data(), part.data());
                for (std::size_t m = 0; m < n; ++m)
                {
                    residual[m] += scale * part[m];
                }
            }
        }

        template <std::size_t d>
        static void trace(const double* u, std::size_t side, face_values_t& values)
        {
            const auto& basis = Basis<degree>::get();
            auto matrices     = same_matrix(basis.phi.data());
            matrices[d]       = basis.trace[side].data();
            apply_tensor<degree + 1, nq, d, degree + 1, 1>(matrices, u, values.data());
        }

        /// The integral of a flux over the face `side`, tested on the basis of the cell: the
        /// contribution of an outgoing flux to the residual is minus this value.
        template <std::size_t d>
        static void test_on_face(const face_values_t& flux, std::size_t side, double scale, std::array<double, n>& out)
        {
            const auto& basis = Basis<degree>::get();
            auto matrices     = same_matrix(basis.phi_w.data());
            matrices[d]       = basis.trace[side].data(); // a column: trace_i
            apply_tensor<nq, degree + 1, d, 1, degree + 1>(matrices, flux.data(), out.data());
            std::transform(out.begin(),
                           out.end(),
                           out.begin(),
                           [scale](double value)
                           {
                               return value * scale;
                           });
        }

        template <std::size_t d>
        double rusanov(const point_t& x, double left, double right) const
        {
            const double speed = std::max(m_law.speed(x, left)[d], m_law.speed(x, right)[d]);
            return 0.5 * (m_law.flux(x, left)[d] + m_law.flux(x, right)[d] - speed * (right - left));
        }

        /// Adds a contribution computed on `computed` to the residual of `cell`, which is the same cell
        /// or, at a level jump, its parent.
        template <class Cell>
        static void add_to(double* residual, const Cell& cell, const Cell& computed, const std::array<double, n>& contribution)
        {
            double* to = residual + offset(cell);
            if (cell.level == computed.level)
            {
                for (std::size_t m = 0; m < n; ++m)
                {
                    to[m] += contribution[m];
                }
                return;
            }
            std::array<std::size_t, dim> child;
            for (std::size_t d = 0; d < dim; ++d)
            {
                child[d] = static_cast<std::size_t>(computed.indices[d] & 1);
            }
            std::array<double, n> coarse;
            restrict_from_child<degree>(child, contribution.data(), coarse.data());
            for (std::size_t m = 0; m < n; ++m)
            {
                to[m] += coarse[m];
            }
        }

        template <std::size_t d, class Mesh, class Field>
        void add_face_terms(const Mesh& mesh, Field& residual, const Field& u) const
        {
            DirectionVector<dim> direction;
            direction.fill(0);
            direction(d) = 1;

            // every level, not only those of the cells of this rank: at a level jump with another rank, the coarse
            // level may be absent here
            const auto stencil = make_stencil_analyzer(in_out_stencil<dim>(direction));
            for (std::size_t level = mesh.min_level(); level <= mesh.max_level(); ++level)
            {
                for_each_interior_interface(mesh,
                                            level,
                                            direction,
                                            stencil,
                                            [&](const auto& cells, const auto& computed)
                                            {
                                                face_values_t left;
                                                face_values_t right;
                                                trace<d>(u.data() + offset(computed[0]), 1, left);
                                                trace<d>(u.data() + offset(computed[1]), 0, right);
                                                face_values_t flux;
                                                for (std::size_t q = 0; q < n_face_points; ++q)
                                                {
                                                    flux[q] = rusanov<d>(face_point<d>(computed[0], 1, q), left[q], right[q]);
                                                }
                                                const double scale = 1. / computed[0].length;
                                                std::array<double, n> contribution;
                                                test_on_face<d>(flux, 1, -scale, contribution);
                                                add_to(residual.data(), cells[0], computed[0], contribution);
                                                test_on_face<d>(flux, 0, scale, contribution);
                                                add_to(residual.data(), cells[1], computed[1], contribution);
                                            });
            }

            if (!mesh.is_periodic(d))
            {
                if (!m_exterior)
                {
                    throw std::invalid_argument("DGOperator: call exterior_value() to give the state outside a non-periodic domain");
                }
                for (const std::size_t side : {std::size_t{0}, std::size_t{1}})
                {
                    direction(d) = side == 1 ? 1 : -1;
                    for_each_boundary_interface__direction(
                        mesh,
                        direction,
                        [&](const auto& cell, const auto&)
                        {
                            face_values_t inner;
                            trace<d>(u.data() + offset(cell), side, inner);
                            face_values_t flux;
                            for (std::size_t q = 0; q < n_face_points; ++q)
                            {
                                const auto x       = face_point<d>(cell, side, q);
                                const double outer = m_exterior(x, inner[q]);
                                flux[q]            = side == 1 ? rusanov<d>(x, inner[q], outer) : rusanov<d>(x, outer, inner[q]);
                            }
                            std::array<double, n> contribution;
                            test_on_face<d>(flux, side, (side == 1 ? -1. : 1.) / cell.length, contribution);
                            add_to(residual.data(), cell, cell, contribution);
                        });
                }
            }

            if constexpr (d + 1 < dim)
            {
                add_face_terms<d + 1>(mesh, residual, u);
            }
        }

        Law m_law;
        exterior_t m_exterior;
    };

    template <std::size_t degree, std::size_t dim, class Law>
    auto make_dg_operator(Law law)
    {
        return DGOperator<degree, dim, Law>(std::move(law));
    }

    /**
     * The minmod slope limiter of Cockburn and Shu, on the cells of the finest level: where the slope of a
     * cell along a direction exceeds the differences of the means of its neighbours, it is reduced to them and
     * the modes above the slopes are dropped. The mean is unchanged.
     *
     * The adaptation refines the cells around a discontinuity up to the finest level, so this is what the
     * limiter of the uniform scheme does there. `tvb` is the constant M of the TVB variant: a slope below
     * M h^2 is never limited, which keeps the accuracy at smooth extrema. The domain must be periodic.
     */
    template <std::size_t degree, class Field>
        requires dg_field<degree, Field>
    void limit(Field& u, double tvb = 0.)
    {
        if constexpr (degree > 0)
        {
            constexpr std::size_t dim = Field::dim;
            constexpr std::size_t n   = Field::n_comp;
            using mesh_id_t           = typename Field::mesh_t::mesh_id_t;

            const auto& mesh = u.mesh();
            for (std::size_t d = 0; d < dim; ++d)
            {
                if (!mesh.is_periodic(d))
                {
                    throw std::invalid_argument("dg::limit: the limiter reads the neighbours through the periodic ghosts");
                }
            }

            update_ghosts<degree>(u);
            ScopedTimer timer("dg limiter");
            const std::size_t level = mesh.max_level();
            const double threshold  = tvb * mesh.cell_length(level) * mesh.cell_length(level);
            const double to_slope   = std::sqrt(3.); // the mode of degree 1 is sqrt(3) (2 xi - 1)

            const auto minmod = [&](double a, double b, double c)
            {
                if (std::abs(a) <= threshold)
                {
                    return a;
                }
                if (a > 0. && b > 0. && c > 0.)
                {
                    return std::min({a, b, c});
                }
                if (a < 0. && b < 0. && c < 0.)
                {
                    return std::max({a, b, c});
                }
                return 0.;
            };

            for_each_interval(
                mesh[mesh_id_t::cells][level],
                [&](std::size_t, const auto& i, const auto& index)
                {
                    const std::size_t first = memory_offset(mesh, {level, i.start, index});
                    std::array<std::array<std::size_t, 2>, dim> neighbours;
                    neighbours[0] = {first - 1, first + 1};
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        auto below = index;
                        auto above = index;
                        below[d - 1] -= 1;
                        above[d - 1] += 1;
                        neighbours[d] = {memory_offset(mesh, {level, i.start, below}), memory_offset(mesh, {level, i.start, above})};
                    }

                    for (std::size_t ii = 0; ii < i.size(); ++ii)
                    {
                        double* cell = u.data() + (first + ii) * n;
                        std::array<double, dim> slopes;
                        bool limited = false;
                        for (std::size_t d = 0; d < dim; ++d)
                        {
                            const double slope = to_slope * cell[ipow(degree + 1, d)];
                            const double lower = cell[0] - u.data()[(neighbours[d][0] + ii) * n];
                            const double upper = u.data()[(neighbours[d][1] + ii) * n] - cell[0];
                            slopes[d]          = minmod(slope, lower, upper);
                            limited            = limited || std::abs(slopes[d] - slope) > 1e-14;
                        }
                        if (limited)
                        {
                            std::fill_n(cell + 1, n - 1, 0.);
                            for (std::size_t d = 0; d < dim; ++d)
                            {
                                cell[ipow(degree + 1, d)] = slopes[d] / to_slope;
                            }
                        }
                    }
                });
        }
    }

    /**
     * One step of the SSP Runge-Kutta scheme of Cockburn and Shu: order 2 for the degrees 0 and 1, order 3
     * above. `post_stage(u)` runs after each stage, for a limiter. `stage` and `residual` are work fields on
     * the mesh of u.
     */
    template <std::size_t degree, class Field, class Operator, class PostStage>
        requires dg_field<degree, Field>
    void ssp_rk_step(Field& u, Field& stage, Field& residual, const Operator& op, double dt, PostStage&& post_stage)
    {
        // stage = a u + b (stage + dt L(stage)) on the cells
        const auto combine = [&](double a, double b)
        {
            op(residual, stage);
            for_each_interval(u.mesh(),
                              [&](std::size_t, const auto& i, const auto&)
                              {
                                  const auto lo = static_cast<std::size_t>(i.index + i.start) * Field::n_comp;
                                  const auto hi = static_cast<std::size_t>(i.index + i.end) * Field::n_comp;
                                  for (std::size_t k = lo; k < hi; ++k)
                                  {
                                      stage.data()[k] = a * u.data()[k] + b * (stage.data()[k] + dt * residual.data()[k]);
                                  }
                              });
            post_stage(stage);
        };

        stage = u;
        combine(0., 1.);
        if constexpr (degree <= 1)
        {
            combine(0.5, 0.5);
        }
        else
        {
            combine(0.75, 0.25);
            combine(1. / 3., 2. / 3.);
        }
        samurai::swap(u, stage);
    }
}
