// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <bit>
#include <cmath>
#include <concepts>
#include <cstdint>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <CLI/CLI.hpp>

#include "../algorithm/graduation.hpp"
#include "../algorithm/update.hpp"
#include "../arguments.hpp"
#include "../boundary.hpp"
#include "../box.hpp"
#include "../field.hpp"
#include "../field/concepts.hpp"
#include "../load_balancing/load_balancer.hpp"
#include "../load_balancing/strategies/sfc.hpp"
#include "../load_balancing/weight.hpp"
#include "../numeric/enclosure.hpp"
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

    /// The block layout of Adapt::adapt_to_initial_condition, used on a domain periodic in every direction
    /// and without hole only. It sets the memory and the time of the call, never its result: the cells and
    /// the values are the same, bit for bit, whatever the layout.
    ///
    /// The levels from `level + depth` to the max level are computed one block at a time. A block is a
    /// cell of `level`, held at the max level with a halo of `halo` cells of level `level + depth - 2`
    /// around it. A member left at `automatic` is chosen from the levels of the mesh. Level 0 computes
    /// the uniform mesh at the max level instead, without blocks.
    ///
    /// The halo carries the cells that the decisions of the block read: the details of the cells next
    /// to the block, through the prediction stencil, and the graduation. It must hold at least the
    /// prediction stencil radius, the minimal halo when the prediction stencil radius and the
    /// graduation width are 1; the call checks this bound first. Once the blocks are assembled, a mesh
    /// that is not graded means a halo too small and throws std::invalid_argument.
    ///
    /// Blocks need a domain without boundary: periodic in every direction, without hole. At a
    /// boundary, the details read outer ghosts that the boundary conditions fill from the ghosts of
    /// the coarser levels, down to min_level - 1, so they depend on cells arbitrarily far from the
    /// block and no halo holds them. On a domain with a boundary, an automatic layout computes the
    /// uniform mesh at the max level, and a layout set by the caller throws std::invalid_argument.
    struct initial_condition_blocks
    {
        static constexpr std::size_t automatic = std::numeric_limits<std::size_t>::max();

        std::size_t level = automatic;
        std::size_t depth = automatic;
        std::size_t halo  = 3;
    };

    /// An initial condition that can also be evaluated on a box, with enclosures of the coordinates; see
    /// box_evaluable.
    template <class InitialCondition>
    struct box_evaluable_function
    {
        InitialCondition function;
    };

    /// Marks an initial condition for Adapt::adapt_to_initial_condition as callable on an
    /// enclosure_point as well as on a point. The adaptation then skips the regions where the initial
    /// condition is constant, with the same result, bit for bit.
    ///
    /// `initial_condition` must be generic in its argument, `[](const auto& x)`, and must compute its
    /// value with the operations an enclosure supports: arithmetic, comparisons, the functions listed in
    /// enclosure, called unqualified, and `auto` for the intermediate values instead of `double`.
    template <class InitialCondition>
    auto box_evaluable(InitialCondition&& initial_condition)
    {
        return box_evaluable_function<std::decay_t<InitialCondition>>{std::forward<InitialCondition>(initial_condition)};
    }

    namespace detail
    {
        template <class T>
        inline constexpr bool is_box_evaluable = false;

        template <class InitialCondition>
        inline constexpr bool is_box_evaluable<box_evaluable_function<InitialCondition>> = true;

        /// The threshold of the details of the families whose children are at `level`.
        SAMURAI_INLINE double level_epsilon(double epsilon, std::size_t dim, std::size_t max_level, std::size_t level)
        {
            return std::ldexp(epsilon, -static_cast<int>(dim * (max_level - level)));
        }
    }

    namespace detail
    {
        /// The block layout for a mesh with the levels min_level to max_level, or none when the uniform
        /// mesh at the max level is computed directly. An automatic depth tries 7, 6 then 5, which keep
        /// the halo overhead 1 + 2 halo 2^(2 - depth) per direction low; an automatic level balances a
        /// block, 2^(dim (max_level - level)) cells, with the level level + depth - 1, 2^(dim (level +
        /// depth - 1)) cells.
        /// @param min_halo the smallest halo, the prediction stencil radius
        /// @param bounded whether the domain has a boundary, where blocks cannot give the result of the
        ///        uniform mesh
        /// @throws std::invalid_argument if the members set by the caller give no layout, if they ask for
        ///         blocks on a domain with a boundary, or if the halo is smaller than `min_halo` or than
        ///         one cell
        SAMURAI_INLINE std::optional<initial_condition_blocks> resolve_initial_condition_blocks(const initial_condition_blocks& blocks,
                                                                                                std::size_t min_level,
                                                                                                std::size_t max_level,
                                                                                                std::size_t min_halo,
                                                                                                bool bounded)
        {
            constexpr std::size_t automatic = initial_condition_blocks::automatic;
            if (blocks.level == 0)
            {
                return std::nullopt;
            }
            if (bounded)
            {
                if (blocks.level == automatic && blocks.depth == automatic)
                {
                    return std::nullopt;
                }
                throw std::invalid_argument(
                    "initial_condition_blocks: blocks need a domain without boundary, periodic in every direction and without hole; "
                    "at a boundary, the outer ghosts that the details read depend on cells far from the block. Leave the level and "
                    "the depth automatic to compute the uniform mesh at the max level.");
            }
            if (blocks.halo < std::max(min_halo, std::size_t{1}))
            {
                throw std::invalid_argument(fmt::format("initial_condition_blocks: the halo of {} cells is smaller than the prediction "
                                                        "stencil radius, {}; it must hold at least max(1, radius) cells",
                                                        blocks.halo,
                                                        min_halo));
            }
            const std::vector<std::size_t> depths = blocks.depth == automatic ? std::vector<std::size_t>{7, 6, 5}
                                                                              : std::vector<std::size_t>{blocks.depth};
            for (const std::size_t depth : depths)
            {
                std::size_t level = blocks.level;
                if (level == automatic)
                {
                    const std::size_t balanced = max_level + 1 >= depth ? (max_level + 1 - depth) / 2 : 0;
                    const std::size_t lowest   = min_level + 2 >= depth ? min_level + 2 - depth : 0;
                    level                      = std::max({balanced, lowest, std::size_t{1}});
                }
                // The blocks decide the levels level + depth to max_level, all above min_level + 1.
                if (depth >= 2 && level >= 1 && level + depth <= max_level && level + depth - 2 >= min_level)
                {
                    return initial_condition_blocks{level, depth, blocks.halo};
                }
            }
            if (blocks.level == automatic && blocks.depth == automatic)
            {
                return std::nullopt;
            }
            throw std::invalid_argument(
                fmt::format("initial_condition_blocks: level {} and depth {} give no block layout for the levels {} to {}: "
                            "it needs depth >= 2, level >= 1, level + depth <= max level and "
                            "level + depth - 2 >= min level",
                            blocks.level == automatic ? std::string{"automatic"} : std::to_string(blocks.level),
                            blocks.depth == automatic ? std::string{"automatic"} : std::to_string(blocks.depth),
                            min_level,
                            max_level));
        }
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

        /// Adapts the mesh to an initial condition, with the cells and the values of the mesh uniform at
        /// the max level; on a domain periodic in every direction and without hole, without storing that
        /// uniform mesh.
        ///
        /// Elsewhere, on a domain with a boundary or a hole, the automatic layout builds the uniform mesh
        /// at the max level and needs its memory, unless `initial_condition` is wrapped in box_evaluable,
        /// which never builds it. More than one MPI process throws.
        ///
        /// The result is defined on the mesh uniform at the max level: each of its cells holds the cell
        /// average of `initial_condition`, computed by the Gauss-Legendre quadrature `quadrature`, and
        /// each coarser cell the field projection of its children. From there, the levels are coarsened
        /// one at a time, from the max level down to min_level + 1, with the criterion and the graduation
        /// of operator(), until each level stops changing. A coarsened cell gets the field projection of
        /// its children, never a new quadrature. Every value read by the criterion is thus a function of
        /// the initial condition and of the cell only, and the result does not depend on the order of
        /// the computation.
        ///
        /// The current mesh gives the domain only: its cells, its start level in particular, do not
        /// change the result. On a domain without boundary, the levels from `blocks.level +
        /// blocks.depth` to the max level are computed one block at a time, the coarser ones on the mesh
        /// assembled from the blocks, so that the peak memory is far below that of the uniform mesh. See
        /// initial_condition_blocks.
        ///
        /// `initial_condition` is called at every quadrature point of every cell of the max level, and
        /// again at those of the halos of the blocks. It must be pure: a point gives the same value
        /// whatever the call.
        ///
        /// The fields that share the mesh without being the field of make_MRAdapt are not transferred:
        /// resize and set them after the call.
        ///
        /// @param config the multiresolution configuration, overridden by the command-line options as in
        ///        operator(); its max_iterations() is not read
        /// @param initial_condition callable on a point `xt::xtensor_fixed<double, xt::xshape<dim>>`,
        ///        returning a scalar for a scalar field, or `n_comp` values for a vector field
        /// @param quadrature the Gauss-Legendre quadrature of the cell averages
        /// @param blocks the block layout
        /// @throws std::invalid_argument if `config` uses relative details, which depend on the mesh,
        ///         if `blocks` gives no layout, if it sets a layout on a domain with a boundary, or if its
        ///         halo is too small: smaller than the prediction stencil radius, checked first, or giving
        ///         an assembled mesh that is not graded, checked once all the blocks are computed
        /// @throws std::runtime_error with more than one MPI process
        template <class InitialCondition, std::size_t quadrature_degree>
        void adapt_to_initial_condition(mra_config& config,
                                        InitialCondition&& initial_condition,
                                        const GaussLegendre<quadrature_degree>& quadrature,
                                        const initial_condition_blocks& blocks = {});

        /// Adapts the mesh to an initial condition with the default quadrature of the cell averages,
        /// GaussLegendre<default_initial_quadrature_degree>; see the overload above.
        template <class InitialCondition>
        void
        adapt_to_initial_condition(mra_config& config, InitialCondition&& initial_condition, const initial_condition_blocks& blocks = {});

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
        /// coarsens them, and refines them too if `refine` is set.
        struct pass_t
        {
            std::size_t first_level;
            std::size_t last_level;
            bool refine;
            /// Whether the current mesh is graded, so that tags that leave its cells unchanged make a fixed
            /// point without a graduation.
            bool graded = false;
        };

        template <class... Fields>
        bool harten(const mra_config& cfg, const pass_t& pass, Fields&... other_fields);

        /// Coarsens the levels one at a time, from the max level down to `last_level`, each until it
        /// stops changing. The coarsened cells get the field projection of their children.
        void coarsen_level_by_level(const mra_config& cfg, std::size_t last_level);

        /// The cell average of `initial_condition` over `cell`, a scalar or `n_comp` values. One compiled
        /// copy serves every cell, so that a function constant on two cells gives the same average, bit
        /// for bit, whatever the compiler contracts.
        template <class InitialCondition, std::size_t quadrature_degree, class Cell>
        SAMURAI_NOINLINE static auto
        cell_average(const GaussLegendre<quadrature_degree>& quadrature, const Cell& cell, InitialCondition& initial_condition);

        /// Builds a graded mesh between the leaves of the result and the uniform mesh at the max level,
        /// with the values of the result, without visiting the regions where `initial_condition` is
        /// constant: a cell of the result is left whole when the initial condition is constant on its
        /// parent dilated by the prediction stencil radius, and when the detail of a constant field is
        /// below the thresholds of its families.
        template <class InitialCondition, std::size_t quadrature_degree>
        void assemble_lazily(const mra_config& cfg, InitialCondition& initial_condition, const GaussLegendre<quadrature_degree>& quadrature);

        /// The largest detail, in absolute value, of a field equal to `value` everywhere, over the
        /// positions of a child in its family.
        double constant_field_detail(double value) const;

        /// Builds, one block at a time, the mesh holding the cells of the result from level
        /// blocks.level + blocks.depth to the max level, and the cells of level blocks.level + blocks.depth
        /// - 1 elsewhere, with their values.
        template <class InitialCondition, std::size_t quadrature_degree>
        void assemble_blocks(const mra_config& cfg,
                             InitialCondition& initial_condition,
                             const GaussLegendre<quadrature_degree>& quadrature,
                             const initial_condition_blocks& blocks);

        using indices_t = typename mesh_t::cell_t::indices_t;
        using shift_t   = DirectionVector<dim>;

        /// A cell of a block kept for the assembled mesh, with its value.
        template <class Value>
        struct kept_cell
        {
            std::size_t level;
            indices_t indices;
            Value value;
        };

        /// Whether the domain has a boundary: a direction that is not periodic, or a hole.
        bool domain_has_a_boundary() const;

        /// The translations of the domain that bring its cells across a periodic boundary next to it, the
        /// identity included.
        std::vector<shift_t> periodic_domain_shifts() const;

        /// The mesh of the block `block`, a cell of level blocks.level: the cells of the max level of the
        /// block and its halo, on a non-periodic domain made of them only, with the cells across a periodic
        /// boundary brought back next to the block by `shifts`.
        mesh_t make_block_mesh(const indices_t& block, const initial_condition_blocks& blocks, const std::vector<shift_t>& shifts) const;

        /// Sets each cell of `block_field`, all of the max level, to the cell average of `initial_condition`,
        /// over the cell of the domain that it stands for when it lies across a periodic boundary.
        template <class InitialCondition, std::size_t quadrature_degree>
        void fill_block_with_max_level_averages(TField& block_field,
                                                InitialCondition& initial_condition,
                                                const GaussLegendre<quadrature_degree>& quadrature) const;

        /// Adds to `kept_cells` and `kept` the cells of `block_field` inside the block `block` of level `level`.
        template <class Value>
        static void keep_cells_owned_by_block(const TField& block_field,
                                              const indices_t& block,
                                              std::size_t level,
                                              cl_type& kept_cells,
                                              std::vector<kept_cell<Value>>& kept);

        /// @throws std::invalid_argument if the graduation changes `assembled`, which means a halo of
        ///         `blocks` too small
        void check_assembled_mesh_is_graded(const typename mesh_t::ca_type& assembled, const initial_condition_blocks& blocks) const;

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

        // A block runs an adaptation that holds the prediction function of this one by reference.
        template <bool, class, class, class...>
        friend class Adapt;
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
            const pass_t pass{.first_level = std::max(min_level, std::size_t{1}), .last_level = max_level - i, .refine = true};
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
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::coarsen_level_by_level(const mra_config& cfg, std::size_t last_level)
    {
        const auto& mesh = m_fields.mesh();
        for (std::size_t level = mesh.max_level(); level >= last_level && level > mesh.min_level(); --level)
        {
            // The mesh comes out of a graduation: the uniform mesh, the assembled blocks or the cells left whole, then
            // the previous pass.
            const pass_t coarsening{.first_level = level, .last_level = level, .refine = false, .graded = true};
            do
            {
                reset_detail_and_tag();
            } while (!harten(cfg, coarsening));
        }
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree, class Cell>
    auto Adapt<enlarge_, PredictionFn, TField, TFields...>::cell_average(const GaussLegendre<quadrature_degree>& quadrature,
                                                                         const Cell& cell,
                                                                         InitialCondition& initial_condition)
    {
        if constexpr (scalar_field<TField>)
        {
            return quadrature.template average<1>(cell, initial_condition);
        }
        else
        {
            return quadrature.template average<TField::n_comp>(cell, initial_condition);
        }
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::adapt_to_initial_condition(mra_config& cfg,
                                                                                       InitialCondition&& initial_condition,
                                                                                       const initial_condition_blocks& blocks)
    {
        adapt_to_initial_condition(cfg,
                                   std::forward<InitialCondition>(initial_condition),
                                   GaussLegendre<default_initial_quadrature_degree>{},
                                   blocks);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::adapt_to_initial_condition(mra_config& cfg,
                                                                                       InitialCondition&& initial_condition,
                                                                                       const GaussLegendre<quadrature_degree>& quadrature,
                                                                                       const initial_condition_blocks& blocks)
    {
        static_assert(sizeof...(TFields) == 0, "adapt_to_initial_condition: the adaptation must be driven by one field");

#ifdef SAMURAI_WITH_MPI
        if (mpi::communicator world; world.size() > 1)
        {
            throw std::runtime_error(
                fmt::format("Adapt::adapt_to_initial_condition is not implemented with several MPI processes ({} here).", world.size()));
        }
#endif
        cfg.parse_args();
        if (cfg.relative_detail())
        {
            throw std::invalid_argument("Adapt::adapt_to_initial_condition: relative details (mra_config::relative_detail, --mr-rel-detail) "
                                        "are normalised over the current mesh, so the result would depend on the computation; use absolute "
                                        "details.");
        }

        ScopedTimer timer("initial condition adaptation");
        auto& mesh                  = m_fields.mesh();
        const std::size_t min_level = mesh.min_level();
        const std::size_t max_level = mesh.max_level();

        [[maybe_unused]] constexpr auto prediction_radius = static_cast<std::size_t>(mesh_t::config_t::prediction_stencil_radius);
        if constexpr (detail::is_box_evaluable<std::decay_t<InitialCondition>>)
        {
            static_assert(scalar_field<TField>, "adapt_to_initial_condition: a box_evaluable initial condition drives a scalar field only");
#ifdef __FAST_MATH__
            static_assert(sizeof(TField) == 0,
                          "adapt_to_initial_condition: a box_evaluable initial condition needs IEEE arithmetic, not -ffast-math");
#endif
            assemble_lazily(cfg, initial_condition.function, quadrature);
        }
        else if (const auto layout = detail::resolve_initial_condition_blocks(blocks,
                                                                              min_level,
                                                                              max_level,
                                                                              prediction_radius,
                                                                              domain_has_a_boundary()))
        {
            assemble_blocks(cfg, initial_condition, quadrature, *layout);
        }
        else
        {
            typename mesh_t::ca_type uniform_cells;
            uniform_cells.set_origin_point(mesh.origin_point());
            uniform_cells.set_scaling_factor(mesh.scaling_factor());
            uniform_cells[max_level] = mesh.domain();
            mesh_t uniform{uniform_cells, mesh};
            mesh.swap(uniform);
            m_fields.resize();
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              m_fields[cell] = cell_average(quadrature, cell, initial_condition);
                          });
        }
        // From the max level again, after blocks too: the levels that the blocks decided take one
        // confirming pass each.
        coarsen_level_by_level(cfg, min_level + 1);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::assemble_blocks(const mra_config& cfg,
                                                                            InitialCondition& initial_condition,
                                                                            const GaussLegendre<quadrature_degree>& quadrature,
                                                                            const initial_condition_blocks& blocks)
    {
        using ca_type = typename mesh_t::ca_type;
        using cell_t  = typename mesh_t::cell_t;
        using value_t = decltype(cell_average(quadrature, std::declval<const cell_t&>(), initial_condition));

        auto& mesh                = m_fields.mesh();
        const std::size_t decided = blocks.level + blocks.depth; // the blocks decide the levels decided to max_level
        const auto shifts         = periodic_domain_shifts();

        std::vector<kept_cell<value_t>> kept;
        cl_type kept_cells(mesh.origin_point(), mesh.scaling_factor());
        for_each_interval(mesh.domain(blocks.level),
                          [&](std::size_t, const auto& interval, const auto& index)
                          {
                              for (auto i = interval.start; i < interval.end; ++i)
                              {
                                  indices_t block;
                                  block[0] = i;
                                  for (std::size_t d = 1; d < dim; ++d)
                                  {
                                      block[d] = index[d - 1];
                                  }

                                  auto block_mesh = make_block_mesh(block, blocks, shifts);
                                  TField block_field(m_fields.name(), block_mesh);
                                  block_field.copy_bc_from(m_fields);
                                  fill_block_with_max_level_averages(block_field, initial_condition, quadrature);

                                  // The prediction function is shared, not copied: it may be move-only or hold a state.
                                  Adapt<enlarge_, std::remove_reference_t<PredictionFn>&, TField> block_adapt(m_prediction_fn, block_field);
                                  block_adapt.coarsen_level_by_level(cfg, decided);

                                  keep_cells_owned_by_block(block_field, block, blocks.level, kept_cells, kept);
                              }
                          });

        ca_type assembled{kept_cells, false};
        check_assembled_mesh_is_graded(assembled, blocks);

        mesh_t assembled_mesh{assembled, mesh};
        mesh.swap(assembled_mesh);
        m_fields.resize();
        for (const auto& cell : kept)
        {
            m_fields[cell_t(mesh.origin_point(), mesh.scaling_factor(), cell.level, cell.indices, mesh.get_index(cell.level, cell.indices))] = cell.value;
        }
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    bool Adapt<enlarge_, PredictionFn, TField, TFields...>::domain_has_a_boundary() const
    {
        using lca_type = typename mesh_t::lca_type;
        using box_t    = Box<coord_index_t, dim>;
        using point_t  = typename box_t::point_t;

        const auto& mesh   = m_fields.mesh();
        const auto& domain = mesh.domain();
        for (std::size_t d = 0; d < dim; ++d)
        {
            if (!mesh.is_periodic(d))
            {
                return true;
            }
        }
        // Periodic in every direction, the domain still has a boundary around a hole: it is not its
        // bounding box.
        const auto min_indices = domain.min_indices();
        const auto max_indices = domain.max_indices();
        point_t lo;
        point_t hi;
        for (std::size_t d = 0; d < dim; ++d)
        {
            lo[d] = min_indices[d];
            hi[d] = max_indices[d];
        }
        lca_type bounding_box(domain.level(), box_t{lo, hi});
        return !difference(bounding_box, domain).empty();
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    auto Adapt<enlarge_, PredictionFn, TField, TFields...>::periodic_domain_shifts() const -> std::vector<shift_t>
    {
        const auto& mesh      = m_fields.mesh();
        const auto& periodic  = mesh.periodicity();
        const auto domain_min = mesh.domain().min_indices();
        const auto domain_max = mesh.domain().max_indices();
        std::vector<shift_t> shifts;
        static_nested_loop<dim, -1, 2>(
            [&](const auto& direction)
            {
                shift_t shift;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    if (direction[d] != 0 && !periodic[d])
                    {
                        return;
                    }
                    shift[d] = direction[d] * (domain_max[d] - domain_min[d]);
                }
                shifts.push_back(shift);
            });
        return shifts;
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    auto Adapt<enlarge_, PredictionFn, TField, TFields...>::make_block_mesh(const indices_t& block,
                                                                            const initial_condition_blocks& blocks,
                                                                            const std::vector<shift_t>& shifts) const -> mesh_t
    {
        using lca_type = typename mesh_t::lca_type;
        using box_t    = Box<coord_index_t, dim>;
        using point_t  = typename box_t::point_t;

        const auto& mesh             = m_fields.mesh();
        const std::size_t max_level  = mesh.max_level();
        const std::size_t halo_level = blocks.level + blocks.depth - 2; // the halo is made of cells of this level
        const auto block_width       = static_cast<coord_index_t>(coord_index_t{1} << (max_level - blocks.level));
        const auto halo_width        = static_cast<coord_index_t>(static_cast<coord_index_t>(blocks.halo) << (max_level - halo_level));

        point_t lo;
        point_t hi;
        for (std::size_t d = 0; d < dim; ++d)
        {
            lo[d] = block[d] * block_width - halo_width;
            hi[d] = (block[d] + 1) * block_width + halo_width;
        }
        lca_type box(max_level, box_t{lo, hi});
        box.set_origin_point(mesh.origin_point());
        box.set_scaling_factor(mesh.scaling_factor());

        cl_type block_list(mesh.origin_point(), mesh.scaling_factor());
        for (const auto& shift : shifts)
        {
            intersection(translate(mesh.domain(), shift), box)(
                [&](const auto& cells, const auto& index)
                {
                    block_list[max_level][index].add_interval(cells);
                });
        }

        // The halo absorbs what differs from the whole domain near its outer boundary. The configuration
        // of the mesh is already resolved: the command line must not override the levels of the block.
        auto block_config = mesh.cfg();
        block_config.min_level(halo_level).start_level(max_level).periodic(false).disable_args_parse();
        return mesh_t{
            typename mesh_t::ca_type{block_list, false},
            block_config
        };
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree>
    void
    Adapt<enlarge_, PredictionFn, TField, TFields...>::fill_block_with_max_level_averages(TField& block_field,
                                                                                          InitialCondition& initial_condition,
                                                                                          const GaussLegendre<quadrature_degree>& quadrature) const
    {
        using cell_t = typename mesh_t::cell_t;

        const auto& mesh      = m_fields.mesh();
        const auto& periodic  = mesh.periodicity();
        const auto domain_min = mesh.domain().min_indices();
        const auto domain_max = mesh.domain().max_indices();
        for_each_cell(block_field.mesh(),
                      [&](const auto& cell)
                      {
                          indices_t indices = cell.indices;
                          bool across       = false;
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              if (periodic[d] && (indices[d] < domain_min[d] || indices[d] >= domain_max[d]))
                              {
                                  indices[d] += indices[d] < domain_min[d] ? domain_max[d] - domain_min[d] : domain_min[d] - domain_max[d];
                                  across = true;
                              }
                          }
                          block_field[cell] = across
                                                ? cell_average(quadrature,
                                                               cell_t(mesh.origin_point(), mesh.scaling_factor(), cell.level, indices, 0),
                                                               initial_condition)
                                                : cell_average(quadrature, cell, initial_condition);
                      });
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class Value>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::keep_cells_owned_by_block(const TField& block_field,
                                                                                      const indices_t& block,
                                                                                      std::size_t level,
                                                                                      cl_type& kept_cells,
                                                                                      std::vector<kept_cell<Value>>& kept)
    {
        for_each_cell(block_field.mesh(),
                      [&](const auto& cell)
                      {
                          for (std::size_t d = 0; d < dim; ++d)
                          {
                              if ((cell.indices[d] >> (cell.level - level)) != block[d])
                              {
                                  return;
                              }
                          }
                          kept_cells[cell.level].add_cell(cell);
                          kept.push_back({cell.level, cell.indices, block_field[cell]});
                      });
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::check_assembled_mesh_is_graded(const typename mesh_t::ca_type& assembled,
                                                                                           const initial_condition_blocks& blocks) const
    {
        const auto& mesh = m_fields.mesh();
        auto graded      = assembled;
        make_graduation(graded,
                        mesh.domain_pyramid(),
                        mesh.mpi_neighbourhood(),
                        mesh.periodicity(),
                        mesh.graduation_width(),
                        mesh.max_stencil_radius(),
                        mesh.neighbourhood_scope());
        if (!(graded == assembled))
        {
            throw std::invalid_argument(
                fmt::format("Adapt::adapt_to_initial_condition: the blocks of level {} and depth {} give a mesh that "
                            "is not graded: the halo of {} cells is too small; increase initial_condition_blocks::halo",
                            blocks.level,
                            blocks.depth,
                            blocks.halo));
        }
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
            const double eps_l = detail::level_epsilon(cfg.epsilon(), dim, max_level, level);

            auto subset_1 = intersection(mesh[mesh_id_t::cells][level], mesh[mesh_id_t::all_cells][level - 1]).on(level - 1);

            subset_1.apply_op(mr_criteria(m_detail, m_tag, eps_l, cfg.regularity() + dim));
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
        times::timers.stop("tag finalization");

        times::timers.start("mesh update");
        using ca_type = typename mesh_t::ca_type;

        // Fixed-point detection BEFORE constructing the new mesh: the
        // construction builds every derived mesh id and, with MPI, exchanges
        // the full meshes with the neighbouring subdomains - all of it thrown
        // away when the adaptation has converged.
        auto unchanged = [&](const ca_type& cells)
        {
            times::timers.start("fixed-point check");
#ifdef SAMURAI_WITH_MPI
            mpi::communicator world;
            const bool same = mpi::all_reduce(world, mesh[mesh_id_t::cells] == cells, std::logical_and());
#else
            const bool same = (mesh[mesh_id_t::cells] == cells);
#endif // SAMURAI_WITH_MPI
            times::timers.stop("fixed-point check");
            return same;
        };

        ca_type new_ca = update_cell_array_from_tag(mesh[mesh_id_t::cells], m_tag);
        // The graduation of a graded mesh gives it back.
        if (pass.graded && unchanged(new_ca))
        {
            times::timers.stop("mesh update");
            return true;
        }
        make_graduation(new_ca,
                        mesh.domain_pyramid(),
                        mesh.mpi_neighbourhood(),
                        mesh.periodicity(),
                        mesh.graduation_width(),
                        mesh.max_stencil_radius(),
                        mesh.neighbourhood_scope());
        if (unchanged(new_ca))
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

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    double Adapt<enlarge_, PredictionFn, TField, TFields...>::constant_field_detail(double value) const
    {
        // A periodic box at the max level, wide enough for the prediction stencil of its parents: every
        // family sees the field constant around it, in each position of its child.
        using ca_type    = typename mesh_t::ca_type;
        using index_yz_t = xt::xtensor_fixed<coord_index_t, xt::xshape<dim - 1>>;

        const auto& mesh             = m_fields.mesh();
        const std::size_t max_level  = mesh.max_level();
        constexpr std::size_t radius = mesh_t::config_t::prediction_stencil_radius;
        const auto width             = static_cast<coord_index_t>(8 * std::max(radius, std::size_t{1}));

        cl_type list(mesh.origin_point(), mesh.scaling_factor());
        index_yz_t yz;
        if constexpr (dim == 1)
        {
            list[max_level][yz].add_interval({0, width});
        }
        else if constexpr (dim == 2)
        {
            for (yz[0] = 0; yz[0] < width; ++yz[0])
            {
                list[max_level][yz].add_interval({0, width});
            }
        }
        else
        {
            for (yz[1] = 0; yz[1] < width; ++yz[1])
            {
                for (yz[0] = 0; yz[0] < width; ++yz[0])
                {
                    list[max_level][yz].add_interval({0, width});
                }
            }
        }
        auto config = mesh.cfg();
        config.min_level(max_level - 2).start_level(max_level).periodic(true);
        mesh_t box_mesh{
            ca_type{list, false},
            config
        };

        TField field(m_fields.name(), box_mesh);
        field.fill(value);
        update_ghost_mr(field);
        typename inner_fields_type::detail_t detail("detail", box_mesh);
        detail.fill(0);
        ghosts_below_cells(box_mesh, max_level - 1).apply_op(compute_detail(detail, field));

        double largest = 0;
        bool finite    = true;
        for_each_cell(box_mesh[mesh_id_t::cells][max_level],
                      [&](const auto& cell)
                      {
                          const double d = std::abs(detail[cell]);
                          finite         = finite && std::isfinite(d);
                          largest        = std::max(largest, d);
                      });
        return finite ? largest : std::numeric_limits<double>::infinity();
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::assemble_lazily(const mra_config& cfg,
                                                                            InitialCondition& initial_condition,
                                                                            const GaussLegendre<quadrature_degree>& quadrature)
    {
        using ca_type  = typename mesh_t::ca_type;
        using lca_type = typename mesh_t::lca_type;
        using cell_t   = typename mesh_t::cell_t;
        using bounds_t = std::array<coord_index_t, dim>;

        auto& mesh                   = m_fields.mesh();
        const std::size_t min_level  = mesh.min_level();
        const std::size_t max_level  = mesh.max_level();
        constexpr std::size_t radius = mesh_t::config_t::prediction_stencil_radius;
        const auto origin            = mesh.origin_point();
        const double scaling         = mesh.scaling_factor();
        const auto& periodic         = mesh.periodicity();

        // The cells of each level whose descendants at the max level all lie in the domain.
        std::vector<lca_type> inside(max_level + 1);
        for (std::size_t level = 0; level <= max_level; ++level)
        {
            const lca_type& coarse = mesh.domain(level);
            inside[level]          = lca_type(difference(coarse, difference(coarse, mesh.domain()).on(level)).on(level));
        }

        // The cells P of each level whose E(P), the parent of P dilated by the prediction stencil radius,
        // lies in the domain, up to the periodic directions. Level 0 has no parent: E(P) is P dilated.
        std::array<bool, dim> bounded_directions;
        for (std::size_t d = 0; d < dim; ++d)
        {
            bounded_directions[d] = !periodic[d];
        }
        std::vector<lca_type> eligible(max_level + 1);
        for (std::size_t level = min_level; level < max_level; ++level)
        {
            const std::size_t parent_level = level == 0 ? 0 : level - 1;
            const lca_type interior(contract(inside[parent_level], radius, bounded_directions));
            eligible[level] = lca_type(intersection(interior, interior).on(level));
        }

        // The bounds of the domain at the max level, for the periodic images.
        const auto domain_min = mesh.domain().min_indices();
        const auto domain_max = mesh.domain().max_indices();

        // The index of a cell in a level cell array, or -1.
        auto position = [](const lca_type& set, const indices_t& indices) -> std::ptrdiff_t
        {
            if (set.empty())
            {
                return -1;
            }
            const auto row = find(set, indices);
            return row < 0 ? -1 : static_cast<std::ptrdiff_t>(set[0][static_cast<std::size_t>(row)].index + indices[0]);
        };
        auto contains = [&](const lca_type& set, const indices_t& indices)
        {
            return position(set, indices) >= 0;
        };

        // The threshold that the detail of a constant field must not exceed so that no family under a
        // cell of `level` is significant: the families of level + 1 have the smallest ones.
        auto detail_threshold = [&](std::size_t level)
        {
            const std::size_t fine  = level + 1;
            const double eps        = detail::level_epsilon(cfg.epsilon(), dim, max_level, fine);
            const double fine_eps   = std::pow(2.0, cfg.regularity() + static_cast<double>(dim)) * eps;
            const double coarse_eps = fine_eps / (1 << dim);
            double threshold        = std::min(eps, coarse_eps);
            if (fine < max_level)
            {
                threshold = std::min(threshold, fine_eps);
            }
            return threshold;
        };

        std::map<double, double> average_of;       // the average of a cell where the initial condition is a given double
        std::map<std::uint64_t, double> detail_of; // the detail of a constant field, by the bits of its value

        // The average shared by the cells of the max level in the box [lower, upper) of `level`, or none
        // when the initial condition may not be constant there. The box may cross a periodic boundary.
        auto box_average = [&](std::size_t level, const bounds_t& lower, const bounds_t& upper) -> std::optional<double>
        {
            const std::size_t shift = max_level - level;

            // The pieces of the box inside the domain, per direction, at the max level.
            std::array<std::vector<std::pair<coord_index_t, coord_index_t>>, dim> pieces;
            for (std::size_t d = 0; d < dim; ++d)
            {
                const coord_index_t lo = lower[d] << shift;
                const coord_index_t hi = upper[d] << shift;
                if (!periodic[d])
                {
                    pieces[d].emplace_back(lo, hi);
                    continue;
                }
                const coord_index_t period = domain_max[d] - domain_min[d];
                if (hi - lo >= period)
                {
                    pieces[d].emplace_back(domain_min[d], domain_max[d]);
                    continue;
                }
                if (lo < domain_min[d])
                {
                    pieces[d].emplace_back(lo + period, domain_max[d]);
                    pieces[d].emplace_back(domain_min[d], hi);
                }
                else if (hi > domain_max[d])
                {
                    pieces[d].emplace_back(lo, domain_max[d]);
                    pieces[d].emplace_back(domain_min[d], hi - period);
                }
                else
                {
                    pieces[d].emplace_back(lo, hi);
                }
            }

            std::optional<double> shared;
            bool constant = true;
            std::array<std::size_t, dim> choice{};
            static_nested_loop<dim, 0, 2>(
                [&](const auto& which)
                {
                    if (!constant)
                    {
                        return;
                    }
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        if (static_cast<std::size_t>(which[d]) >= pieces[d].size())
                        {
                            return;
                        }
                        choice[d] = static_cast<std::size_t>(which[d]);
                    }
                    // The enclosure of the coordinates of the quadrature points of the piece, with a margin
                    // for their rounding.
                    const double fine_length = cell_length(scaling, max_level);
                    std::array<enclosure, dim> coordinates{};
                    indices_t first;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        const auto [lo, hi] = pieces[d][choice[d]];
                        first[d]            = lo;
                        const double x_lo   = origin[d] + fine_length * static_cast<double>(lo);
                        const double x_hi   = origin[d] + fine_length * static_cast<double>(hi);
                        const double margin = 8 * std::numeric_limits<double>::epsilon()
                                            * (std::abs(origin[d])
                                               + fine_length * std::max(std::abs(static_cast<double>(lo)), std::abs(static_cast<double>(hi))));
                        coordinates[d] = enclosure::varying(x_lo - margin, x_hi + margin);
                    }
                    detail::enclosure_undecided = false;
                    const enclosure value       = initial_condition(enclosure_point<dim>(coordinates));
                    if (detail::enclosure_undecided || !value.is_constant())
                    {
                        constant = false;
                        return;
                    }
                    // A degenerate enclosure gives the double itself; an invariant one is computed again,
                    // on one cell of the piece.
                    const cell_t cell(origin, scaling, max_level, first, 0);
                    double average = 0;
                    if (value.lower() == value.upper())
                    {
                        auto [it, inserted] = average_of.try_emplace(value.lower(), 0.);
                        if (inserted)
                        {
                            it->second = cell_average(quadrature, cell, initial_condition);
                        }
                        average = it->second;
                    }
                    else
                    {
                        average = cell_average(quadrature, cell, initial_condition);
                    }
                    if (shared && std::bit_cast<std::uint64_t>(*shared) != std::bit_cast<std::uint64_t>(average))
                    {
                        constant = false;
                        return;
                    }
                    shared = average;
                });
            if (!constant)
            {
                return std::nullopt;
            }
            return shared;
        };

        // Whether a field equal to `average` has no significant detail under a cell of `level`.
        auto quiet = [&](double average, std::size_t level)
        {
            auto [it, inserted] = detail_of.try_emplace(std::bit_cast<std::uint64_t>(average), 0.);
            if (inserted)
            {
                it->second = constant_field_detail(average);
            }
            return it->second <= detail_threshold(level);
        };

        cl_type leaf_list(origin, scaling);
        std::vector<std::vector<std::pair<indices_t, double>>> leaves(max_level + 1);
        auto add_leaf = [&](std::size_t level, const indices_t& indices, double value)
        {
            leaf_list[level].add_cell(cell_t(origin, scaling, level, indices, 0));
            leaves[level].emplace_back(indices, value);
        };

        auto cell_box = [](const indices_t& indices, coord_index_t dilation)
        {
            bounds_t lower;
            bounds_t upper;
            for (std::size_t d = 0; d < dim; ++d)
            {
                lower[d] = indices[d] - dilation;
                upper[d] = indices[d] + 1 + dilation;
            }
            return std::make_pair(lower, upper);
        };

        // A cell of the max level, with its average, computed unless the initial condition is constant on it.
        auto add_finest = [&](const indices_t& indices)
        {
            const auto [lower, upper] = cell_box(indices, 0);
            if (const auto average = box_average(max_level, lower, upper))
            {
                add_leaf(max_level, indices, *average);
            }
            else
            {
                add_leaf(max_level, indices, cell_average(quadrature, cell_t(origin, scaling, max_level, indices, 0), initial_condition));
            }
        };

        auto visit = [&](auto& self, std::size_t level, const indices_t& indices) -> void
        {
            if (level == max_level)
            {
                add_finest(indices);
                return;
            }
            if (max_level >= 2 && contains(eligible[level], indices))
            {
                indices_t parent = indices;
                if (level > 0)
                {
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        parent[d] = indices[d] >> 1;
                    }
                }
                const auto [lower, upper]   = cell_box(parent, static_cast<coord_index_t>(radius));
                const std::size_t box_level = level == 0 ? 0 : level - 1;
                if (const auto average = box_average(box_level, lower, upper); average && quiet(*average, level))
                {
                    add_leaf(level, indices, *average);
                    return;
                }
            }
            if (level + 1 == max_level && contains(inside[level], indices))
            {
                // The children are cells of the max level: one evaluation on the parent may give them all.
                const auto [lower, upper] = cell_box(indices, 0);
                if (const auto average = box_average(level, lower, upper))
                {
                    static_nested_loop<dim, 0, 2>(
                        [&](const auto& stencil)
                        {
                            indices_t child;
                            for (std::size_t d = 0; d < dim; ++d)
                            {
                                child[d] = 2 * indices[d] + stencil[d];
                            }
                            add_leaf(max_level, child, *average);
                        });
                    return;
                }
            }
            static_nested_loop<dim, 0, 2>(
                [&](const auto& stencil)
                {
                    indices_t child;
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        child[d] = 2 * indices[d] + stencil[d];
                    }
                    if (contains(mesh.domain(level + 1), child))
                    {
                        self(self, level + 1, child);
                    }
                });
        };

        times::timers.start("initial condition: descent");
        for_each_cell(mesh.domain(min_level),
                      [&](const auto& cell)
                      {
                          visit(visit, min_level, cell.indices);
                      });
        times::timers.stop("initial condition: descent");
        times::timers.start("initial condition: graduation");

        // The leaves of the result refine none of these cells; the graduation refines them only.
        const ca_type leaf_cells{leaf_list};
        ca_type graded = leaf_cells;
        make_graduation(graded,
                        mesh.domain_pyramid(),
                        mesh.mpi_neighbourhood(),
                        mesh.periodicity(),
                        mesh.graduation_width(),
                        mesh.max_stencil_radius(),
                        mesh.neighbourhood_scope());

        times::timers.stop("initial condition: graduation");
        times::timers.start("initial condition: mesh and values");
        // The values of the leaves, in the order of their cell array.
        std::vector<double> leaf_values(leaf_cells.nb_cells());
        for (std::size_t level = 0; level <= max_level; ++level)
        {
            for (const auto& [indices, value] : leaves[level])
            {
                leaf_values[static_cast<std::size_t>(position(leaf_cells[level], indices))] = value;
            }
        }

        mesh_t graded_mesh{graded, mesh};
        mesh.swap(graded_mesh);
        m_fields.resize();
        for_each_cell(mesh[mesh_id_t::cells],
                      [&](const auto& cell)
                      {
                          // A cell the graduation added lies in a leaf, whose value it takes.
                          indices_t ancestor = cell.indices;
                          for (std::size_t level = cell.level;; --level)
                          {
                              if (const auto at = position(leaf_cells[level], ancestor); at >= 0)
                              {
                                  m_fields[cell] = leaf_values[static_cast<std::size_t>(at)];
                                  return;
                              }
                              if (level == 0)
                              {
                                  throw std::logic_error("Adapt::adapt_to_initial_condition: a cell of the graded mesh lies in no leaf");
                              }
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  ancestor[d] >>= 1;
                              }
                          }
                      });
        times::timers.stop("initial condition: mesh and values");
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
