// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <concepts>
#include <stdexcept>
#include <type_traits>
#include <utility>

#include <CLI/CLI.hpp>

#include "../algorithm/graduation.hpp"
#include "../algorithm/update.hpp"
#include "../arguments.hpp"
#include "../boundary.hpp"
#include "../field.hpp"
#include "../field/concepts.hpp"
#include "../load_balancing/load_balancer.hpp"
#include "../load_balancing/strategies/sfc.hpp"
#include "../load_balancing/weight.hpp"
#include "../numeric/gauss_legendre.hpp"
#include "../timers.hpp"
#include "config.hpp"
#include "criteria.hpp"
#include "operators.hpp"
#include "rel_detail.hpp"

namespace samurai
{
    struct stencil_graduation
    {
        static auto call(samurai::Dim<1>)
        {
            return xt::xtensor_fixed<int, xt::xshape<2, 1>>{{1}, {-1}};
        }

        static auto call(samurai::Dim<2>)
        {
            return xt::xtensor_fixed<int, xt::xshape<4, 2>>{
                {1,  1 },
                {-1, -1},
                {-1, 1 },
                {1,  -1}
            };
            // return xt::xtensor_fixed<int, xt::xshape<4, 2>> stencil{{ 1,  0},
            //                                                         {-1,  0},
            //                                                         { 0,  1},
            //                                                         { 0,
            //                                                         -1}};
        }

        static auto call(samurai::Dim<3>)
        {
            return xt::xtensor_fixed<int, xt::xshape<8, 3>>{
                {1,  1,  1 },
                {-1, 1,  1 },
                {1,  -1, 1 },
                {-1, -1, 1 },
                {1,  1,  -1},
                {-1, 1,  -1},
                {1,  -1, -1},
                {-1, -1, -1}
            };
            // return xt::xtensor_fixed<int, xt::xshape<6, 3>> stencil{{ 1,  0,
            // 0},
            //                                                         {-1,  0,
            //                                                         0}, { 0,
            //                                                         1,  0},
            //                                                         { 0, -1,
            //                                                         0}, { 0,
            //                                                         0,  1},
            //                                                         { 0,  0,
            //                                                         -1}};
        }
    };

    namespace detail
    {
        template <class... TFields>
        struct get_fields_type
        {
            using fields_t = Field_tuple<TFields...>;
            using mesh_t   = typename fields_t::mesh_t;
            using common_t = typename fields_t::common_t;
            using detail_t = VectorField<mesh_t, common_t, detail::compute_n_comp<TFields...>()>;
        };

        template <class TField>
        struct get_fields_type<TField>
        {
            using fields_t = TField&;
            using mesh_t   = typename TField::mesh_t;
            using detail_t = std::conditional_t<scalar_field<TField>,
                                                ScalarField<mesh_t, typename TField::value_type>,
                                                VectorField<mesh_t, typename TField::value_type, TField::n_comp>>;
        };
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    class Adapt
    {
      public:

        // PredictionFn is the type make_MRAdapt deduced, so it is either L& (the
        // adaptation holds a reference) or L (it holds a moved-in copy). The
        // constraint accepts exactly what a PredictionFn&& parameter binds to.
        template <class Fn>
            requires std::is_convertible_v<Fn&&, PredictionFn&&>
        Adapt(Fn&& prediction_fn, TField& field, TFields&... fields)
            : m_prediction_fn(std::forward<Fn>(prediction_fn))
            , m_fields(field, fields...)
            , m_detail("detail", field.mesh())
            , m_tag("tag", field.mesh())
        {
        }

        template <class... Fields>
        void operator()(mra_config& config, Fields&... other_fields);

        template <class... Fields>
        void operator()(double eps, double regularity, Fields&... other_fields);

        /**
         * @brief Adapts the mesh to an initial condition, raising the levels from a coarse mesh.
         *
         * Starting from the current mesh, typically uniform at a coarse level (see
         * mesh_config::start_level), the call builds the mesh and the field that the multiresolution
         * analysis of the initial condition gives on a mesh uniform at the max level, without ever
         * building that uniform mesh. The cells and the values do not depend on the start level: they
         * are the same, bit for bit, from a coarse mesh and from a mesh uniform at the max level.
         *
         * The field holds the cell average of `initial_condition`, computed by the Gauss-Legendre
         * quadrature `quadrature` at the level of each cell. The averages are computed again after
         * every change of the mesh: no value is ever predicted from another level.
         *
         * 1. Refinement: passes that refine by one level every cell whose detail exceeds
         *    2^(regularity - dim - margin) eps_l, where margin is
         *    mra_config::initial_refinement_margin, and coarsen none, until a pass refines nothing.
         *    The usual refinement test, 2^(regularity + dim) eps_l, guesses the details of the children
         *    from the detail of the cell; the lower threshold refines every cell whose children the
         *    coarsening could keep.
         * 2. Coarsening: from the max level down to min_level + 1, passes that coarsen the cells of
         *    that level only, until a pass changes nothing. The tags, the graduation and the
         *    thresholds are those of operator().
         *
         * The field passed to make_MRAdapt must be the only one that drives the adaptation.
         * `other_fields` follow the mesh by prediction, as in operator(). The mesh must hold no cell
         * at level 0, which has no detail. The call is collective with MPI, and counts as one call
         * of operator() for `--load-balancing-at`.
         *
         * @param config the multiresolution configuration, overridden by the command-line options as
         *        in operator(); its max_iterations() is not read
         * @param initial_condition callable on a point `xt::xtensor_fixed<double, xt::xshape<dim>>`,
         *        returning a scalar for a scalar field, or `n_comp` values for a vector field
         * @param quadrature the Gauss-Legendre quadrature of the cell averages
         * @param other_fields fields that follow the mesh without driving the adaptation
         * @throws std::invalid_argument if the mesh has cells at level 0 and its max level is above 0
         */
        template <class InitialCondition, std::size_t quadrature_degree, class... Fields>
            requires(field_like<Fields> && ...)
        void adapt_to_initial_condition(mra_config& config,
                                        InitialCondition&& initial_condition,
                                        const GaussLegendre<quadrature_degree>& quadrature,
                                        Fields&... other_fields);

        /**
         * @brief Adapts the mesh to an initial condition, with the default quadrature of the cell
         * averages: GaussLegendre<default_initial_quadrature_degree>.
         */
        template <class InitialCondition, class... Fields>
            requires(field_like<Fields> && ...)
        void adapt_to_initial_condition(mra_config& config, InitialCondition&& initial_condition, Fields&... other_fields);

      private:

        using inner_fields_type = detail::get_fields_type<TField, TFields...>;
        using fields_t          = typename inner_fields_type::fields_t;
        using mesh_t            = typename inner_fields_type::mesh_t;
        using mesh_id_t         = typename mesh_t::mesh_id_t;
        using detail_t          = typename inner_fields_type::detail_t;
        using tag_t             = ScalarField<mesh_t, std::uint8_t>;

        static constexpr std::size_t dim = mesh_t::dim;
        static constexpr bool enlarge_v  = enlarge_;

        using interval_t    = typename mesh_t::interval_t;
        using coord_index_t = typename interval_t::coord_index_t;
        using cl_type       = typename mesh_t::cl_type;

      public:

        /// Degree of the polynomials that the default quadrature of adapt_to_initial_condition integrates
        /// exactly: twice the order of the prediction plus one, 7 (4 points per direction) for a
        /// prediction stencil radius of 1.
        static constexpr std::size_t default_initial_quadrature_degree = 2 * (2 * mesh_t::config_t::prediction_stencil_radius + 1) + 1;

      private:

        /// What one adaptation pass does: it tags the cells of the levels first_level to last_level,
        /// with the refinement test 2^refinement_regularity eps_l, and refines, coarsens, or both.
        struct pass_t
        {
            std::size_t first_level;
            std::size_t last_level;
            double refinement_regularity;
            bool refine;
            bool coarsen;
        };

        template <class... Fields>
        bool harten(const mra_config& cfg, const pass_t& pass, Fields&... other_fields);

        template <class InitialCondition, std::size_t quadrature_degree>
        void set_cell_averages(InitialCondition& initial_condition, const GaussLegendre<quadrature_degree>& quadrature);

        void reset_detail_and_tag();

        template <class... Fields>
        void balance_load(Fields&... other_fields);

        PredictionFn m_prediction_fn;
        fields_t m_fields; // NOLINT(cppcoreguidelines-avoid-const-or-ref-data-members)
        detail_t m_detail;
        tag_t m_tag;
#ifdef SAMURAI_WITH_MPI
        load_balancing::LoadBalancer<load_balancing::SFC<load_balancing::Hilbert>> m_balancer;
        std::size_t m_adapt_ite{0};
#endif
    };

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class... Fields>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::operator()(mra_config& cfg, Fields&... other_fields)
    {
        ScopedTimer timer("mesh adaptation");
        auto& mesh            = m_fields.mesh();
        std::size_t min_level = mesh.min_level();
        std::size_t max_level = mesh.max_level();

        if (min_level == max_level)
        {
            return;
        }

        cfg.parse_args();
        const std::size_t max_iterations = std::min(cfg.max_iterations(), max_level - min_level);
        for (std::size_t i = 0; i < max_iterations; ++i)
        {
            // Iteration i tags the levels up to max_level - i only.
            reset_detail_and_tag();
            const pass_t pass{std::max(min_level, std::size_t{1}), max_level - i, cfg.regularity() + dim, true, true};
            if (harten(cfg, pass, other_fields...))
            {
                break;
            }
        }
        balance_load(other_fields...);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::reset_detail_and_tag()
    {
        m_detail.resize();
        m_detail.fill(0);
        m_tag.resize();
        m_tag.fill(0);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::set_cell_averages(InitialCondition& initial_condition,
                                                                              const GaussLegendre<quadrature_degree>& quadrature)
    {
        auto& field = m_fields;
        for_each_cell(field.mesh(),
                      [&](const auto& cell)
                      {
                          const double volume = std::pow(cell.length, static_cast<double>(dim));
                          if constexpr (scalar_field<TField>)
                          {
                              field[cell] = quadrature.template quadrature<1>(cell, initial_condition) / volume;
                          }
                          else
                          {
                              field[cell] = xt::eval(quadrature.template quadrature<TField::n_comp>(cell, initial_condition) / volume);
                          }
                      });
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, class... Fields>
        requires(field_like<Fields> && ...)
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::adapt_to_initial_condition(mra_config& cfg,
                                                                                       InitialCondition&& initial_condition,
                                                                                       Fields&... other_fields)
    {
        adapt_to_initial_condition(cfg,
                                   std::forward<InitialCondition>(initial_condition),
                                   GaussLegendre<default_initial_quadrature_degree>{},
                                   other_fields...);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree, class... Fields>
        requires(field_like<Fields> && ...)
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::adapt_to_initial_condition(mra_config& cfg,
                                                                                       InitialCondition&& initial_condition,
                                                                                       const GaussLegendre<quadrature_degree>& quadrature,
                                                                                       Fields&... other_fields)
    {
        static_assert(sizeof...(TFields) == 0, "adapt_to_initial_condition: the adaptation must be driven by one field");

        auto& mesh                  = m_fields.mesh();
        const std::size_t min_level = mesh.min_level();
        const std::size_t max_level = mesh.max_level();

        // The mesh object stays the same through the passes: each one swaps the new cells into it.
        auto set_initial_condition = [&]()
        {
            set_cell_averages(initial_condition, quadrature);
        };

        set_initial_condition();
        if (min_level == max_level)
        {
            return;
        }
        // A cell at level 0 has no parent to compute its detail from: the refinement passes would never
        // refine it.
        bool has_level_0 = mesh[mesh_id_t::cells][0].nb_cells() > 0;
#ifdef SAMURAI_WITH_MPI
        mpi::communicator world;
        has_level_0 = mpi::all_reduce(world, has_level_0, std::logical_or());
#endif
        if (has_level_0)
        {
            throw std::invalid_argument(
                "Adapt::adapt_to_initial_condition: the mesh has cells at level 0, which have no detail and cannot be refined; "
                "start the mesh at level 1 or finer (mesh_config::start_level).");
        }

        cfg.parse_args();
        ScopedTimer timer("mesh adaptation");

        // Refinement: the mesh only grows and cannot go beyond the max level, so the loop ends. The
        // threshold sits below the one above which the coarsening keeps the children of a cell, with
        // the margin for the children whose own detail is large under a small detail of their parent.
        const pass_t refinement{std::max(min_level, std::size_t{1}),
                                max_level,
                                cfg.regularity() - static_cast<double>(dim) - cfg.initial_refinement_margin(),
                                true,
                                false};
        while (true)
        {
            reset_detail_and_tag();
            if (harten(cfg, refinement, other_fields...))
            {
                break;
            }
            set_initial_condition();
        }

        // Coarsening, one level at a time from the finest: the levels finer than `level` are final, so
        // the result does not depend on the mesh the refinement ended with, provided it holds every
        // cell the coarsening keeps. Each level stops changing: a pass only removes cells of `level`,
        // and the graduation only puts back some of them.
        for (std::size_t level = max_level; level > min_level; --level)
        {
            const pass_t coarsening{level, level, cfg.regularity() + dim, false, true};
            while (true)
            {
                reset_detail_and_tag();
                if (harten(cfg, coarsening, other_fields...))
                {
                    break;
                }
                set_initial_condition();
            }
        }
        balance_load(other_fields...);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class... Fields>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::balance_load([[maybe_unused]] Fields&... other_fields)
    {
#ifdef SAMURAI_WITH_MPI
        // Load balancing (MPI): rebalance every args::load_balancing_at adaptations using the SFC Hilbert strategy.
        if (args::load_balancing_at > 0 && m_adapt_ite % args::load_balancing_at == 0)
        {
            const auto weight = load_balancing::weight::uniform();
            if constexpr (std::same_as<fields_t, Field_tuple<TField, TFields...>>)
            {
                std::apply(
                    [&](auto&&... fields)
                    {
                        m_balancer.load_balance(weight, fields..., other_fields...);
                    },
                    m_fields.elements());
            }
            else
            {
                m_balancer.load_balance(weight, m_fields, other_fields...);
            }
        }
        m_adapt_ite++;
#endif
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class... Fields>
    [[deprecated("Use mra_config instead of eps and regularity (see advection_2d example for more information)")]]
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::operator()(double eps, double regularity, Fields&... other_fields)
    {
        operator()(mra_config().epsilon(eps).regularity(regularity), other_fields...);
    }

    // TODO: to remove since it is used at several place
    namespace detail
    {

        template <std::size_t dim>
        auto box_dir();

        template <>
        SAMURAI_INLINE auto box_dir<1>()
        {
            return xt::xtensor_fixed<int, xt::xshape<2, 1>>{{-1}, {1}};
        }

        template <>
        SAMURAI_INLINE auto box_dir<2>()
        {
            return xt::xtensor_fixed<int, xt::xshape<4, 2>>{
                {-1, 1 },
                {1,  1 },
                {-1, -1},
                {1,  -1}
            };
        }

        template <>
        SAMURAI_INLINE auto box_dir<3>()
        {
            return xt::xtensor_fixed<int, xt::xshape<8, 3>>{
                {-1, -1, -1},
                {1,  -1, -1},
                {-1, 1,  -1},
                {1,  1,  -1},
                {-1, -1, 1 },
                {1,  -1, 1 },
                {-1, 1,  1 },
                {1,  1,  1 }
            };
        }
    }

    template <class Mesh>
    void keep_boundary_refined(const Mesh& mesh, auto& tag, const DirectionVector<Mesh::dim>& direction)
    {
        // Since the adaptation process starts at max_level, we just need to flag to `keep` the boundary cells at max_level only.
        // There will never be boundary cells at lower levels.
        auto bdry = domain_boundary_layer(mesh, mesh.max_level(), direction, static_cast<std::size_t>(mesh.max_stencil_radius()));
        for_each_cell(mesh,
                      bdry,
                      [&](auto& cell)
                      {
                          tag[cell] = static_cast<std::uint8_t>(CellFlag::keep);
                      });
    }

    template <class Mesh>
    void keep_boundary_refined(const Mesh& mesh, auto& tag)
    {
        constexpr std::size_t dim = Mesh::dim;

        DirectionVector<dim> direction;
        direction.fill(0);
        for (std::size_t d = 0; d < dim; ++d)
        {
            direction(d) = 1;
            keep_boundary_refined(mesh, tag, direction);
            direction(d) = -1;
            keep_boundary_refined(mesh, tag, direction);
            direction(d) = 0;
        }
    }

    /// Tags to refine the cells below the max level that lie within the max stencil radius of the boundary
    /// of the domain. The refinement passes of Adapt::adapt_to_initial_condition, which start from a coarse
    /// mesh, thus bring the boundary to the max level, where keep_boundary_refined keeps it.
    template <class Mesh>
    void refine_boundary_to_max_level(const Mesh& mesh, auto& tag)
    {
        constexpr std::size_t dim = Mesh::dim;

        DirectionVector<dim> direction;
        direction.fill(0);
        for (std::size_t level = mesh.min_level(); level < mesh.max_level(); ++level)
        {
            for (std::size_t d = 0; d < dim; ++d)
            {
                for (int side : {-1, 1})
                {
                    direction(d) = side;
                    auto bdry    = domain_boundary_layer(mesh, level, direction, static_cast<std::size_t>(mesh.max_stencil_radius()));
                    for_each_cell(mesh,
                                  bdry,
                                  [&](auto& cell)
                                  {
                                      tag[cell] |= static_cast<std::uint8_t>(CellFlag::refine);
                                  });
                }
                direction(d) = 0;
            }
        }
    }

    /// The positions of all_cells[level] that lie below a leaf cell at level + 1 or level + 2: where the
    /// adaptation computes the detail at that level.
    template <class Mesh>
    auto ghosts_below_cells(const Mesh& mesh, std::size_t level)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;
        return intersection(mesh[mesh_id_t::all_cells][level], union_(mesh[mesh_id_t::cells][level + 1], mesh[mesh_id_t::cells][level + 2]))
            .on(level);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class... Fields>
    bool Adapt<enlarge_, PredictionFn, TField, TFields...>::harten(const mra_config& cfg, const pass_t& pass, Fields&... other_fields)
    {
        auto& mesh = m_fields.mesh();

        std::size_t min_level = mesh.min_level();
        std::size_t max_level = mesh.max_level();

        for_each_cell(mesh[mesh_id_t::cells],
                      [&](auto& cell)
                      {
                          m_tag[cell] = static_cast<std::uint8_t>(CellFlag::keep);
                      });

        update_ghost_mr(m_fields);

        //--------------------//
        // Detail computation //
        //--------------------//

        // The detail is computed at every position of all_cells[level] lying below a leaf cell (at
        // level+1 or level+2). The set is not contracted near non-periodic boundaries: there, the
        // prediction stencil reads the outer ghosts filled by the boundary conditions.

        times::timers.start("detail computation");
        for (std::size_t level = ((min_level > 0) ? min_level - 1 : 0); level < pass.last_level; ++level)
        {
            ghosts_below_cells(mesh, level).apply_op(compute_detail(m_detail, m_fields));
        }

        if (cfg.relative_detail())
        {
            compute_relative_detail(m_detail, m_fields);
        }
        times::timers.stop("detail computation");

        times::timers.start("tag cells");
        // Cells at level 0 have no coarser level to read the detail from, so they cannot be
        // reconsidered for refinement here (level - 1 would underflow); they keep whatever tag
        // they already carry.
        for (std::size_t level = pass.first_level; level <= pass.last_level; ++level)
        {
            std::size_t exponent = dim * (max_level - level);
            double eps_l         = cfg.epsilon() / (1 << exponent);

            auto subset_1 = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);

            subset_1.apply_op(mr_criteria(m_detail, m_tag, eps_l, pass.refinement_regularity));
            // TODO: make this update outside the loop with only one communication instead of one per level
            update_tag_subdomains(level, m_tag, true);
        }
        if (!pass.refine)
        {
            // The graduation alone can still refine a cell.
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](auto& cell)
                          {
                              m_tag[cell] &= static_cast<std::uint8_t>(~static_cast<std::uint8_t>(CellFlag::refine));
                          });
        }
        times::timers.stop("tag cells");

        times::timers.start("refine boundary");
        if (args::refine_boundary) // cppcheck-suppress knownConditionTrueFalse
        {
            keep_boundary_refined(mesh, m_tag);
            if (pass.refine && !pass.coarsen)
            {
                refine_boundary_to_max_level(mesh, m_tag);
            }
        }
        times::timers.stop("refine boundary");

        times::timers.start("tag finalization");
        for (std::size_t level = max_level; level > 0; --level)
        {
            auto keep_subset = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);

            update_tag_periodic(level, m_tag);
            update_tag_subdomains(level, m_tag);

            keep_subset.apply_op(maximum(m_tag));
        }
        if (!pass.coarsen)
        {
            // A cell tagged keep is never coarsened, whatever its other tags.
            for_each_cell(mesh[mesh_id_t::cells],
                          [&](auto& cell)
                          {
                              m_tag[cell] |= static_cast<std::uint8_t>(CellFlag::keep);
                          });
        }
        times::timers.stop("tag finalization");

        times::timers.start("mesh update");
        using ca_type = typename mesh_t::ca_type;

        ca_type new_ca = update_cell_array_from_tag(mesh[mesh_id_t::cells], m_tag);
        make_graduation(new_ca,
                        mesh.domain_pyramid(),
                        mesh.mpi_neighbourhood(),
                        mesh.periodicity(),
                        mesh.graduation_width(),
                        mesh.max_stencil_radius(),
                        mesh.neighbourhood_scope());

        // Fixed-point detection BEFORE constructing the new mesh: the
        // construction builds every derived mesh id and, with MPI, exchanges
        // the full meshes with the neighbouring subdomains - all of it thrown
        // away when the adaptation has converged.
        bool fixed_point;
        {
            times::timers.start("fixed-point check");
#ifdef SAMURAI_WITH_MPI
            mpi::communicator world;
            fixed_point = mpi::all_reduce(world, mesh[mesh_id_t::cells] == new_ca, std::logical_and());
#else
            fixed_point = (mesh[mesh_id_t::cells] == new_ca);
#endif // SAMURAI_WITH_MPI
            times::timers.stop("fixed-point check");
        }
        if (fixed_point)
        {
            times::timers.stop("mesh update");
            return true;
        }

        times::timers.start("mesh construction");
        mesh_t new_mesh{new_ca, mesh};
        times::timers.stop("mesh construction");
        times::timers.stop("mesh update");
        update_ghost_mr(other_fields...);

        times::timers.start("fields update");
        update_fields(m_prediction_fn, new_mesh, m_fields, other_fields...);
        m_fields.mesh().swap(new_mesh);
        times::timers.stop("fields update");
        return false;
    }

    template <class Prediction_fn, class... TFields>
        requires(!field_like<Prediction_fn>) && (field_like<TFields> && ...)
    auto make_MRAdapt(Prediction_fn&& prediction_fn, TFields&... fields)
    {
        return Adapt<false, Prediction_fn, TFields...>(std::forward<Prediction_fn>(prediction_fn), fields...);
    }

    template <class... TFields>
        requires(field_like<TFields> && ...)
    auto make_MRAdapt(TFields&... fields)
    {
        return make_MRAdapt(default_config::default_prediction_fn, fields...);
    }

    template <bool enlarge_, class Prediction_fn, class... TFields>
        requires(!field_like<Prediction_fn>) && (field_like<TFields> && ...)
    auto make_MRAdapt(Prediction_fn&& prediction_fn, TFields&... fields)
    {
        return Adapt<enlarge_, Prediction_fn, TFields...>(std::forward<Prediction_fn>(prediction_fn), fields...);
    }

    template <bool enlarge_, class... TFields>
        requires(field_like<TFields> && ...)
    auto make_MRAdapt(TFields&... fields)
    {
        return make_MRAdapt<enlarge_>(default_config::default_prediction_fn, fields...);
    }
} // namespace samurai
