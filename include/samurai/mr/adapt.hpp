// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <concepts>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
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

    /// The block layout of Adapt::adapt_to_initial_condition. It sets the memory and the time of the call,
    /// never its result: the cells and the values are the same, bit for bit, whatever the layout.
    ///
    /// The levels from `level + depth` to the max level are computed one block at a time. A block is a
    /// cell of `level`, held at the max level with a halo of `halo` cells of level `level + depth - 2`
    /// around it. A member left at `automatic` is chosen from the levels of the mesh. Level 0 computes
    /// the uniform mesh at the max level instead, without blocks.
    ///
    /// The halo carries the cells that the decisions of the block read: the details of the cells next
    /// to the block, through the prediction stencil, and the graduation. It must hold at least the
    /// prediction stencil radius, half the ghost width and half the graduation width, rounded up. With
    /// the default ghost width, 2, the default graduation width, 1, and a prediction stencil radius of
    /// 1, the smallest halo is 1 cell. An automatic halo is the smallest one. The call checks this bound
    /// first. Once the blocks are assembled, a mesh that is not graded means a halo too small and throws
    /// std::invalid_argument.
    ///
    /// Near a boundary of the domain, a side that is not periodic or the side of a hole, the details
    /// also read the outer ghosts that the boundary conditions fill, and the decisions spread further.
    /// A block whose halo of 2 ghost_width + 1 cells, or `halo` + ghost_width if it is wider, reaches such
    /// a boundary takes that halo. One pass per level reads a bounded number of cells of that level, so
    /// the halo does not depend on the depth of the block. The holes and the parts of the domain must be
    /// wider than the stencils at level `level + depth - 2`.
    ///
    /// Two cases compute the uniform mesh at the max level instead of blocks, and throw
    /// std::invalid_argument for a layout set by the caller:
    /// - several MPI processes, where the blocks are not implemented yet: the uniform mesh is
    ///   distributed over the processes;
    /// - a domain periodic in some direction and with a hole: there, samurai applies no boundary
    ///   condition on the sides of the hole in the periodic directions, and the mesh of a block, which
    ///   is not periodic, would apply them.
    struct initial_condition_blocks
    {
        static constexpr std::size_t automatic = std::numeric_limits<std::size_t>::max();

        std::size_t level = automatic;
        std::size_t depth = automatic;
        std::size_t halo  = automatic;
    };

    namespace detail
    {
        /// The block layout for a mesh with the levels min_level to max_level, or none when the uniform
        /// mesh at the max level is computed directly. An automatic depth tries 7, 6 then 5, which keep
        /// the halo overhead 1 + 2 halo 2^(2 - depth) per direction low; an automatic level balances a
        /// block, 2^(dim (max_level - level)) cells, with the level level + depth - 1, 2^(dim (level +
        /// depth - 1)) cells.
        /// @param min_halo the smallest halo: the prediction stencil radius, half the ghost width and
        ///        half the graduation width, rounded up
        /// @param refusal why blocks cannot be used, completing "blocks are not implemented ...", or
        ///        empty when they can
        /// @throws std::invalid_argument if the members set by the caller give no layout, if they ask for
        ///         blocks with a `refusal`, or if the halo is smaller than `min_halo` or than one cell
        SAMURAI_INLINE std::optional<initial_condition_blocks> resolve_initial_condition_blocks(const initial_condition_blocks& blocks,
                                                                                                std::size_t min_level,
                                                                                                std::size_t max_level,
                                                                                                std::size_t min_halo,
                                                                                                std::string_view refusal)
        {
            constexpr std::size_t automatic = initial_condition_blocks::automatic;
            if (blocks.level == 0)
            {
                return std::nullopt;
            }
            if (!refusal.empty())
            {
                if (blocks.level == automatic && blocks.depth == automatic)
                {
                    return std::nullopt;
                }
                throw std::invalid_argument(fmt::format("initial_condition_blocks: blocks are not implemented {}. Leave the level and the "
                                                        "depth automatic to compute the uniform mesh at the max level.",
                                                        refusal));
            }
            const std::size_t smallest_halo = std::max(min_halo, std::size_t{1});
            const std::size_t halo          = blocks.halo == automatic ? smallest_halo : blocks.halo;
            if (halo < smallest_halo)
            {
                throw std::invalid_argument(fmt::format("initial_condition_blocks: the halo of {} cells is smaller than {}, the "
                                                        "largest of the prediction stencil radius, half the ghost width and half the graduation "
                                                        "width, rounded up",
                                                        halo,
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
                    return initial_condition_blocks{level, depth, halo};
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
        /// the max level; with blocks, without storing that uniform mesh.
        ///
        /// The result is defined on the mesh uniform at the max level: each of its cells holds the value
        /// of `initial_condition` at its centre, and each coarser cell the field projection of its
        /// children. From there, the levels are coarsened one at a time, from the max level down to
        /// min_level + 1, with the criterion and the graduation of operator(), in one pass per level. A
        /// coarsened cell gets the field projection of its children, never a new value of
        /// `initial_condition`.
        ///
        /// Away from the boundaries, a second pass over a level would change nothing: the values that the
        /// criterion reads depend on the initial condition and on the cell only. Near a boundary, the
        /// outer ghosts also depend on the cells already coarsened: each further pass could carry a
        /// decision further along the boundary, out of the halo of a block.
        ///
        /// The current mesh gives the domain only: its cells, its start level in particular, do not
        /// change the result. The levels from `blocks.level + blocks.depth` to the max level are
        /// computed one block at a time, the coarser ones on the mesh assembled from the blocks, so that
        /// the peak memory is far below that of the uniform mesh. See initial_condition_blocks.
        ///
        /// With several MPI processes, the uniform mesh at the max level is built instead of the blocks,
        /// each process holding the cells of its subdomain; the result does not depend on the number of
        /// processes.
        ///
        /// `initial_condition` is called at the centre of every cell of the max level, and again at
        /// those of the halos of the blocks. It must be pure: a point gives the same value whatever the
        /// call.
        ///
        /// The fields that share the mesh without being the field of make_MRAdapt are not transferred:
        /// resize and set them after the call.
        ///
        /// @param config the multiresolution configuration, overridden by the command-line options as in
        ///        operator(); its max_iterations() is not read
        /// @param initial_condition callable on a point `xt::xtensor_fixed<double, xt::xshape<dim>>`,
        ///        returning a scalar for a scalar field, or `n_comp` values for a vector field
        /// @param blocks the block layout
        /// @throws std::invalid_argument if `config` uses relative details, which depend on the mesh,
        ///         if `blocks` gives no layout, if it sets a layout with several MPI processes or on a
        ///         domain periodic in some direction and with a hole, or if its halo is too small:
        ///         smaller than the prediction stencil radius, half the ghost width or half the
        ///         graduation width, checked first, or giving an assembled mesh that is not graded,
        ///         checked once all the blocks are computed
        template <class InitialCondition>
        void
        adapt_to_initial_condition(mra_config& config, InitialCondition&& initial_condition, const initial_condition_blocks& blocks = {});

        /// Same as the overload above, with the cell average of `initial_condition` over each cell of the
        /// max level, computed by the Gauss-Legendre quadrature `quadrature`, instead of its value at the
        /// centre. `initial_condition` is called at every quadrature point.
        template <class InitialCondition, std::size_t quadrature_degree>
        void adapt_to_initial_condition(mra_config& config,
                                        InitialCondition&& initial_condition,
                                        const GaussLegendre<quadrature_degree>& quadrature,
                                        const initial_condition_blocks& blocks = {});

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

      private:

        /// What one adaptation pass does: it tags the cells of the levels first_level to last_level,
        /// coarsens them, and refines them too if `refine` is set.
        struct pass_t
        {
            std::size_t first_level;
            std::size_t last_level;
            bool refine;
        };

        template <class... Fields>
        bool harten(const mra_config& cfg, const pass_t& pass, Fields&... other_fields);

        /// Coarsens the levels one at a time, from `first_level` down to `last_level`, in one pass each.
        /// The coarsened cells get the field projection of their children.
        void coarsen_level_by_level(const mra_config& cfg, std::size_t first_level, std::size_t last_level);

        /// The adaptation of both overloads of adapt_to_initial_condition: `cell_value` gives the value of
        /// a cell of the max level.
        template <class CellValue>
        void adapt_to_cell_values(mra_config& cfg, CellValue& cell_value, const initial_condition_blocks& blocks);

        /// Builds, one block at a time, the mesh holding the cells of the result from level
        /// blocks.level + blocks.depth to the max level, and the cells of level blocks.level + blocks.depth
        /// - 1 elsewhere, with their values.
        template <class CellValue>
        void assemble_blocks(const mra_config& cfg, CellValue& cell_value, const initial_condition_blocks& blocks);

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

        /// Whether the domain is periodic in some direction and has a hole: it is not its bounding box.
        bool periodic_domain_with_a_hole() const;

        /// The translations of the domain that bring its cells across a periodic boundary next to it, the
        /// identity included.
        std::vector<shift_t> periodic_domain_shifts() const;

        /// The box, at the max level, of the block `block`, a cell of level blocks.level, with a halo of
        /// `halo` cells of level blocks.level + blocks.depth - 2.
        Box<coord_index_t, dim> block_box(const indices_t& block, const initial_condition_blocks& blocks, std::size_t halo) const;

        /// Adds to `list` the cells of the max level of the domain inside `box`, with the cells across a
        /// periodic boundary brought back next to the domain by `shifts`, and returns their number.
        std::size_t add_domain_cells(const Box<coord_index_t, dim>& box, const std::vector<shift_t>& shifts, cl_type& list) const;

        /// The halo of the block `block`: that of `blocks`, or the largest of 2 ghost_width + 1 cells and
        /// of that halo plus ghost_width when this wider halo reaches a boundary of the domain, a side
        /// that is not periodic or the side of a hole.
        std::size_t block_halo(const indices_t& block, const initial_condition_blocks& blocks, const std::vector<shift_t>& shifts) const;

        /// The mesh of the block `block`, a cell of level blocks.level: the cells of the max level of the
        /// block and its halo, see block_halo, on a non-periodic domain made of them only, with the cells
        /// across a periodic boundary brought back next to the block by `shifts`.
        mesh_t make_block_mesh(const indices_t& block, const initial_condition_blocks& blocks, const std::vector<shift_t>& shifts) const;

        /// Sets each cell of `block_field`, all of the max level, to `cell_value` of the cell of the domain
        /// that it stands for when it lies across a periodic boundary.
        template <class CellValue>
        void fill_block_with_max_level_values(TField& block_field, CellValue& cell_value) const;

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
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::coarsen_level_by_level(const mra_config& cfg,
                                                                                   std::size_t first_level,
                                                                                   std::size_t last_level)
    {
        const auto& mesh = m_fields.mesh();
        for (std::size_t level = std::min(first_level, mesh.max_level()); level >= last_level && level > mesh.min_level(); --level)
        {
            const pass_t coarsening{.first_level = level, .last_level = level, .refine = false};
            reset_detail_and_tag();
            harten(cfg, coarsening);
        }
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::adapt_to_initial_condition(mra_config& cfg,
                                                                                       InitialCondition&& initial_condition,
                                                                                       const initial_condition_blocks& blocks)
    {
        auto centre_value = [&initial_condition](const auto& cell)
        {
            return initial_condition(cell.center());
        };
        adapt_to_cell_values(cfg, centre_value, blocks);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::adapt_to_initial_condition(mra_config& cfg,
                                                                                       InitialCondition&& initial_condition,
                                                                                       const GaussLegendre<quadrature_degree>& quadrature,
                                                                                       const initial_condition_blocks& blocks)
    {
        auto cell_average = [&initial_condition, &quadrature](const auto& cell)
        {
            if constexpr (scalar_field<TField>)
            {
                return quadrature.template average<1>(cell, initial_condition);
            }
            else
            {
                return quadrature.template average<TField::n_comp>(cell, initial_condition);
            }
        };
        adapt_to_cell_values(cfg, cell_average, blocks);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class CellValue>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::adapt_to_cell_values(mra_config& cfg,
                                                                                 CellValue& cell_value,
                                                                                 const initial_condition_blocks& blocks)
    {
        static_assert(sizeof...(TFields) == 0, "adapt_to_initial_condition: the adaptation must be driven by one field");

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

        std::string_view refusal;
#ifdef SAMURAI_WITH_MPI
        if (mpi::communicator{}.size() > 1)
        {
            refusal = "with several MPI processes yet";
        }
#endif
        if (refusal.empty() && periodic_domain_with_a_hole())
        {
            refusal = "on a domain periodic in some direction and with a hole, where the sides of the hole get no boundary condition in "
                      "the periodic directions";
        }
        constexpr auto prediction_radius = static_cast<std::size_t>(mesh_t::config_t::prediction_stencil_radius);
        const auto min_halo              = std::max(
            {prediction_radius, static_cast<std::size_t>(mesh.ghost_width() + 1) / 2, (mesh.graduation_width() + 1) / 2});
        std::size_t first_coarsened = max_level;
        if (const auto layout = detail::resolve_initial_condition_blocks(blocks, min_level, max_level, min_halo, refusal))
        {
            assemble_blocks(cfg, cell_value, *layout);
            // The blocks decided the levels layout->level + layout->depth to the max level.
            first_coarsened = layout->level + layout->depth - 1;
        }
        else
        {
            // Each process holds the cells of its subdomain, the whole domain without MPI.
            typename mesh_t::ca_type uniform_cells;
            uniform_cells.set_origin_point(mesh.origin_point());
            uniform_cells.set_scaling_factor(mesh.scaling_factor());
            uniform_cells[max_level] = mesh.subdomain();
            mesh_t uniform{uniform_cells, mesh};
            mesh.swap(uniform);
            m_fields.resize();
            for_each_cell(mesh,
                          [&](const auto& cell)
                          {
                              m_fields[cell] = cell_value(cell);
                          });
        }
        coarsen_level_by_level(cfg, first_coarsened, min_level + 1);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class CellValue>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::assemble_blocks(const mra_config& cfg,
                                                                            CellValue& cell_value,
                                                                            const initial_condition_blocks& blocks)
    {
        using ca_type = typename mesh_t::ca_type;
        using cell_t  = typename mesh_t::cell_t;
        using value_t = std::decay_t<decltype(cell_value(std::declval<const cell_t&>()))>;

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
                                  fill_block_with_max_level_values(block_field, cell_value);

                                  // The prediction function is shared, not copied: it may be move-only or hold a state.
                                  Adapt<enlarge_, std::remove_reference_t<PredictionFn>&, TField> block_adapt(m_prediction_fn, block_field);
                                  block_adapt.coarsen_level_by_level(cfg, block_mesh.max_level(), decided);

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
    bool Adapt<enlarge_, PredictionFn, TField, TFields...>::periodic_domain_with_a_hole() const
    {
        using lca_type = typename mesh_t::lca_type;
        using box_t    = Box<coord_index_t, dim>;
        using point_t  = typename box_t::point_t;

        const auto& mesh = m_fields.mesh();
        if (!mesh.is_periodic())
        {
            return false;
        }
        const auto& domain     = mesh.domain();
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
    auto Adapt<enlarge_, PredictionFn, TField, TFields...>::block_box(const indices_t& block,
                                                                      const initial_condition_blocks& blocks,
                                                                      std::size_t halo) const -> Box<coord_index_t, dim>
    {
        using point_t = typename Box<coord_index_t, dim>::point_t;

        const std::size_t max_level  = m_fields.mesh().max_level();
        const std::size_t halo_level = blocks.level + blocks.depth - 2; // the halo is made of cells of this level
        const auto block_width       = static_cast<coord_index_t>(coord_index_t{1} << (max_level - blocks.level));
        const auto halo_width        = static_cast<coord_index_t>(static_cast<coord_index_t>(halo) << (max_level - halo_level));

        point_t lo;
        point_t hi;
        for (std::size_t d = 0; d < dim; ++d)
        {
            lo[d] = block[d] * block_width - halo_width;
            hi[d] = (block[d] + 1) * block_width + halo_width;
        }
        return {lo, hi};
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    std::size_t Adapt<enlarge_, PredictionFn, TField, TFields...>::add_domain_cells(const Box<coord_index_t, dim>& box,
                                                                                    const std::vector<shift_t>& shifts,
                                                                                    cl_type& list) const
    {
        const auto& mesh            = m_fields.mesh();
        const std::size_t max_level = mesh.max_level();

        typename mesh_t::lca_type box_cells(max_level, box);
        box_cells.set_origin_point(mesh.origin_point());
        box_cells.set_scaling_factor(mesh.scaling_factor());

        std::size_t count = 0;
        for (const auto& shift : shifts)
        {
            intersection(translate(mesh.domain(), shift), box_cells)(
                [&](const auto& cells, const auto& index)
                {
                    list[max_level][index].add_interval(cells);
                    count += static_cast<std::size_t>(cells.size());
                });
        }
        return count;
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    std::size_t Adapt<enlarge_, PredictionFn, TField, TFields...>::block_halo(const indices_t& block,
                                                                              const initial_condition_blocks& blocks,
                                                                              const std::vector<shift_t>& shifts) const
    {
        // At a boundary, the details read the outer ghosts, which the boundary conditions fill from the
        // cells within ghost_width of the boundary and from the coarser levels. 2 ghost_width + 1 cells
        // hold what one pass per level reads, whatever the depth, see initial_condition_blocks; a wide
        // graduation adds ghost_width cells to the halo it takes inside.
        const auto ghost_width   = static_cast<std::size_t>(m_fields.mesh().ghost_width());
        const auto boundary_halo = std::max(2 * ghost_width + 1, blocks.halo + ghost_width);
        // The wider box reaches a boundary when the domain and its periodic images do not cover it.
        const auto box    = block_box(block, blocks, boundary_halo);
        std::size_t cells = 1;
        for (std::size_t d = 0; d < dim; ++d)
        {
            cells *= static_cast<std::size_t>(box.max_corner()[d] - box.min_corner()[d]);
        }
        cl_type unused(m_fields.mesh().origin_point(), m_fields.mesh().scaling_factor());
        return add_domain_cells(box, shifts, unused) < cells ? boundary_halo : blocks.halo;
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    auto Adapt<enlarge_, PredictionFn, TField, TFields...>::make_block_mesh(const indices_t& block,
                                                                            const initial_condition_blocks& blocks,
                                                                            const std::vector<shift_t>& shifts) const -> mesh_t
    {
        const auto& mesh             = m_fields.mesh();
        const std::size_t halo_level = blocks.level + blocks.depth - 2;

        cl_type block_list(mesh.origin_point(), mesh.scaling_factor());
        add_domain_cells(block_box(block, blocks, block_halo(block, blocks, shifts)), shifts, block_list);

        // The halo absorbs what differs from the whole domain near its outer boundary. The configuration
        // of the mesh is already resolved: the command line must not override the levels of the block.
        auto block_config = mesh.cfg();
        block_config.min_level(halo_level).start_level(mesh.max_level()).periodic(false).disable_args_parse();
        return mesh_t{
            typename mesh_t::ca_type{block_list, false},
            block_config
        };
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class CellValue>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::fill_block_with_max_level_values(TField& block_field, CellValue& cell_value) const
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
                          block_field[cell] = across ? cell_value(cell_t(mesh.origin_point(), mesh.scaling_factor(), cell.level, indices, 0))
                                                     : cell_value(cell);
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
            std::size_t exponent = dim * (max_level - level);
            double eps_l         = cfg.epsilon() / (1 << exponent);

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

        ca_type new_ca = update_cell_array_from_tag(mesh[mesh_id_t::cells], m_tag);
        make_graduation(new_ca, mesh);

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
