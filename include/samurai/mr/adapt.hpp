// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <concepts>
#include <limits>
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
    struct initial_condition_blocks
    {
        static constexpr std::size_t automatic = std::numeric_limits<std::size_t>::max();

        std::size_t level = automatic;
        std::size_t depth = automatic;
        std::size_t halo  = 3;
    };

    namespace detail
    {
        /// The block layout for a mesh with the levels min_level to max_level, or none when the uniform
        /// mesh at the max level is computed directly. An automatic depth tries 7, 6 then 5, which keep
        /// the halo overhead 1 + 2 halo 2^(2 - depth) per direction low; an automatic level balances a
        /// block, 2^(dim (max_level - level)) cells, with the level level + depth - 1, 2^(dim (level +
        /// depth - 1)) cells.
        /// @throws std::invalid_argument if the members set by the caller give no layout
        SAMURAI_INLINE std::optional<initial_condition_blocks>
        resolve_initial_condition_blocks(const initial_condition_blocks& blocks, std::size_t min_level, std::size_t max_level)
        {
            constexpr std::size_t automatic = initial_condition_blocks::automatic;
            if (blocks.level == 0)
            {
                return std::nullopt;
            }
            if (blocks.halo == 0)
            {
                throw std::invalid_argument("initial_condition_blocks: the halo must hold at least one cell");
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

        /// Adapts the mesh to an initial condition without storing the mesh uniform at the max level.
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
        /// change the result. The levels from `blocks.level + blocks.depth` to the max level are computed
        /// one block at a time, the coarser ones on the mesh assembled from the blocks, so that the peak
        /// memory is far below that of the uniform mesh; see initial_condition_blocks.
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
        ///         or if `blocks` gives no layout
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
        };

        template <class... Fields>
        bool harten(const mra_config& cfg, const pass_t& pass, Fields&... other_fields);

        /// Coarsens the levels one at a time, from the max level down to `last_level`, each until it
        /// stops changing. The coarsened cells get the field projection of their children.
        void coarsen_level_by_level(const mra_config& cfg, std::size_t last_level);

        /// The cell average of `initial_condition` over `cell`, a scalar or `n_comp` values.
        template <class InitialCondition, std::size_t quadrature_degree, class Cell>
        static auto cell_average(const GaussLegendre<quadrature_degree>& quadrature, const Cell& cell, InitialCondition& initial_condition);

        /// Builds, one block at a time, the mesh holding the cells of the result from level
        /// blocks.level + blocks.depth to the max level, and the cells of level blocks.level + blocks.depth
        /// - 1 elsewhere, with their values.
        template <class InitialCondition, std::size_t quadrature_degree>
        void assemble_blocks(const mra_config& cfg,
                             InitialCondition& initial_condition,
                             const GaussLegendre<quadrature_degree>& quadrature,
                             const initial_condition_blocks& blocks);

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
            const pass_t coarsening{.first_level = level, .last_level = level, .refine = false};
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

        if (const auto layout = detail::resolve_initial_condition_blocks(blocks, min_level, max_level))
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
        coarsen_level_by_level(cfg, min_level + 1);
    }

    template <bool enlarge_, class PredictionFn, class TField, class... TFields>
    template <class InitialCondition, std::size_t quadrature_degree>
    void Adapt<enlarge_, PredictionFn, TField, TFields...>::assemble_blocks(const mra_config& cfg,
                                                                            InitialCondition& initial_condition,
                                                                            const GaussLegendre<quadrature_degree>& quadrature,
                                                                            const initial_condition_blocks& blocks)
    {
        using ca_type    = typename mesh_t::ca_type;
        using lca_type   = typename mesh_t::lca_type;
        using lcl_type   = typename mesh_t::lcl_type;
        using cell_t     = typename mesh_t::cell_t;
        using indices_t  = typename cell_t::indices_t;
        using value_t    = decltype(cell_average(quadrature, std::declval<const cell_t&>(), initial_condition));
        using index_yz_t = xt::xtensor_fixed<coord_index_t, xt::xshape<dim - 1>>;
        using shift_t    = DirectionVector<dim>;

        auto& mesh                   = m_fields.mesh();
        const std::size_t max_level  = mesh.max_level();
        const std::size_t level      = blocks.level;
        const std::size_t decided    = blocks.level + blocks.depth; // the blocks decide the levels decided to max_level
        const std::size_t halo_level = decided - 2;                 // the halo is made of cells of this level
        const auto origin            = mesh.origin_point();
        const double scaling         = mesh.scaling_factor();
        const lca_type& domain       = mesh.domain();
        const auto& periodic         = mesh.periodicity();
        const auto domain_min        = domain.min_indices();
        const auto domain_max        = domain.max_indices();
        const auto block_width       = static_cast<coord_index_t>(coord_index_t{1} << (max_level - level));
        const auto halo_width        = static_cast<coord_index_t>(static_cast<coord_index_t>(blocks.halo) << (max_level - halo_level));

        // The translations of the domain that bring the cells across a periodic boundary into the halos.
        std::vector<shift_t> shifts;
        {
            shift_t shift;
            shift.fill(0);
            static_nested_loop<dim, -1, 2>(
                [&](const auto& direction)
                {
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
        }

        // The mesh of a block: the cells of the max level of the block and its halo, on a domain made of
        // them only. The halo absorbs what differs from the whole domain near its outer boundary.
        auto block_config = mesh.cfg();
        block_config.min_level(halo_level).start_level(max_level).periodic(false);

        struct kept_cell
        {
            std::size_t level;
            indices_t indices;
            value_t value;
        };

        std::vector<kept_cell> kept;
        cl_type kept_cells(origin, scaling);

        for_each_interval(mesh.domain(level),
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

                                  // The cells of the max level in the block and its halo.
                                  std::array<coord_index_t, dim> lo;
                                  std::array<coord_index_t, dim> hi;
                                  for (std::size_t d = 0; d < dim; ++d)
                                  {
                                      lo[d] = block[d] * block_width - halo_width;
                                      hi[d] = (block[d] + 1) * block_width + halo_width;
                                  }
                                  lcl_type box_list(max_level, origin, scaling);
                                  index_yz_t yz;
                                  if constexpr (dim == 1)
                                  {
                                      box_list[yz].add_interval({lo[0], hi[0]});
                                  }
                                  else if constexpr (dim == 2)
                                  {
                                      for (yz[0] = lo[1]; yz[0] < hi[1]; ++yz[0])
                                      {
                                          box_list[yz].add_interval({lo[0], hi[0]});
                                      }
                                  }
                                  else
                                  {
                                      for (yz[1] = lo[2]; yz[1] < hi[2]; ++yz[1])
                                      {
                                          for (yz[0] = lo[1]; yz[0] < hi[1]; ++yz[0])
                                          {
                                              box_list[yz].add_interval({lo[0], hi[0]});
                                          }
                                      }
                                  }
                                  const lca_type box{box_list};

                                  cl_type block_list(origin, scaling);
                                  for (const auto& shift : shifts)
                                  {
                                      intersection(translate(domain, shift), box)(
                                          [&](const auto& cells, const auto& cells_index)
                                          {
                                              block_list[max_level][cells_index].add_interval(cells);
                                          });
                                  }
                                  mesh_t block_mesh{
                                      ca_type{block_list, false},
                                      block_config
                                  };

                                  // The cell averages, on the cell of the domain for a halo cell across a periodic boundary.
                                  TField block_field(m_fields.name(), block_mesh);
                                  block_field.copy_bc_from(m_fields);
                                  for_each_cell(block_mesh,
                                                [&](const auto& cell)
                                                {
                                                    indices_t indices = cell.indices;
                                                    bool across       = false;
                                                    for (std::size_t d = 0; d < dim; ++d)
                                                    {
                                                        if (periodic[d] && (indices[d] < domain_min[d] || indices[d] >= domain_max[d]))
                                                        {
                                                            indices[d] += indices[d] < domain_min[d] ? domain_max[d] - domain_min[d]
                                                                                                     : domain_min[d] - domain_max[d];
                                                            across = true;
                                                        }
                                                    }
                                                    block_field[cell] = across ? cell_average(quadrature,
                                                                                              cell_t(origin, scaling, max_level, indices, 0),
                                                                                              initial_condition)
                                                                               : cell_average(quadrature, cell, initial_condition);
                                                });

                                  Adapt block_adapt(PredictionFn(m_prediction_fn), block_field);
                                  block_adapt.coarsen_level_by_level(cfg, decided);

                                  // The cells of the block itself, levels decided - 1 to max_level.
                                  for_each_cell(block_mesh,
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
                          });

        ca_type assembled{kept_cells, false};
        {
            // The blocks give the graded mesh of the result above the level decided - 1: a graduation that
            // changes it means a halo too small.
            ca_type graded = assembled;
            make_graduation(graded,
                            mesh.domain_pyramid(),
                            mesh.mpi_neighbourhood(),
                            mesh.periodicity(),
                            mesh.graduation_width(),
                            mesh.max_stencil_radius(),
                            mesh.neighbourhood_scope());
            if (!(graded == assembled))
            {
                throw std::logic_error(fmt::format("Adapt::adapt_to_initial_condition: the blocks of level {} and depth {} give a mesh "
                                                   "that is not graded; the halo of {} cells is too small.",
                                                   blocks.level,
                                                   blocks.depth,
                                                   blocks.halo));
            }
        }
        mesh_t assembled_mesh{assembled, mesh};
        mesh.swap(assembled_mesh);
        m_fields.resize();
        for (const auto& cell : kept)
        {
            m_fields[cell_t(origin, scaling, cell.level, cell.indices, mesh.get_index(cell.level, cell.indices))] = cell.value;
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
