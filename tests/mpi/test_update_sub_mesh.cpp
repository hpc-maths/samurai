// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// MRMesh builds its ghosts with detail::build_mr_sub_mesh, which traverses a set expression on the
// cells of a neighbour, or on a periodic image of cells, only if detail::GhostReachFilter says that
// these cells can give a ghost to the rank. These tests check
//  - that the filter skips empty expressions only: the meshes are those built by the same function with
//    a filter that skips nothing, under random refinement and coarsening;
//  - the ghosts themselves, on small coarse/fine meshes whose ghosts are worked out by hand, since an
//    error of build_mr_sub_mesh would be in both meshes of the comparison above;
//  - that the filter does skip the cells that are far away.

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <set>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/mpi/collectives.hpp>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/box.hpp>
#include <samurai/ghost_construction.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace samurai
{
    // A filter for detail::build_mr_sub_mesh with the same answer for all the cells.
    template <bool answer>
    struct ConstantFilter
    {
        template <class Shift>
        bool own_cells_reach(std::size_t, const Shift&) const
        {
            return answer;
        }

        template <class Shift>
        bool neighbour_cells_reach(std::size_t, std::size_t, const Shift&) const
        {
            return answer;
        }
    };

    template <class Config, class Filter>
    class FilteredMRMesh;

    template <class Config, class Filter>
    struct get_mesh_id<FilteredMRMesh<Config, Filter>>
    {
        using type = MRMeshId;
    };

    // A multiresolution mesh whose ghosts are built with another filter than that of MRMesh.
    template <class Config, class Filter>
    class FilteredMRMesh : public Mesh_base<FilteredMRMesh<Config, Filter>, Config>
    {
      public:

        using base_type = Mesh_base<FilteredMRMesh<Config, Filter>, Config>;
        using self_type = FilteredMRMesh<Config, Filter>;
        using config_t  = Config;
        using ca_type   = typename base_type::ca_type;

        static constexpr std::size_t dim = config_t::dim;

        FilteredMRMesh() = default;

        FilteredMRMesh(const Box<double, dim>& b, const config_t& config)
            : base_type(b, config)
        {
        }

        FilteredMRMesh(const ca_type& ca, const config_t& config)
            : base_type(ca, config)
        {
        }

        FilteredMRMesh(const ca_type& ca, const self_type& ref_mesh)
            : base_type(ca, ref_mesh)
        {
        }

        void update_sub_mesh_impl()
        {
            detail::build_mr_sub_mesh(*this, Filter{});
        }
    };

    // Every set expression is traversed: the reference the filter of MRMesh is checked against.
    template <class Config>
    using EveryExpressionMRMesh = FilteredMRMesh<Config, ConstantFilter<true>>;

    template <class Config>
    class FarReachMesh;

    template <class Config>
    struct get_mesh_id<FarReachMesh<Config>>
    {
        using type = MRMeshId;
    };

    // A multiresolution mesh that defines its own ghost reach, longer than the domains of the tests.
    template <class Config>
    class FarReachMesh : public Mesh_base<FarReachMesh<Config>, Config>
    {
      public:

        using base_type = Mesh_base<FarReachMesh<Config>, Config>;

        static constexpr std::size_t dim = Config::dim;
        static constexpr long long reach = 1000;

        FarReachMesh() = default;

        FarReachMesh(const Box<double, dim>& b, const Config& config)
            : base_type(b, config)
        {
        }

        long long ghost_reach_impl() const
        {
            return reach;
        }

        void update_sub_mesh_impl()
        {
            detail::build_mr_sub_mesh(*this, detail::GhostReachFilter<FarReachMesh>(*this, this->ghost_reach()));
        }
    };

    // The cells of the neighbours and the periodic images are all ignored.
    template <class Config>
    using NoExpressionMRMesh = FilteredMRMesh<Config, ConstantFilter<false>>;

    namespace
    {
        namespace mpi = boost::mpi;

        std::uint64_t mix(std::uint64_t x)
        {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }

        // A number in [0, 1) drawn from the seed, the level and the indices of a cell: the same on every
        // rank, so that the random meshes do not depend on the partition.
        template <std::size_t dim>
        double draw(std::uint64_t seed, std::size_t level, const std::array<int, dim>& index)
        {
            std::uint64_t h = mix(mix(seed) ^ level);
            for (std::size_t d = 0; d < dim; ++d)
            {
                h = mix(h ^ static_cast<std::uint64_t>(static_cast<std::int64_t>(index[d])));
            }
            return static_cast<double>(h >> 11) / static_cast<double>(1ULL << 53);
        }

        // The intervals of a level cell array in their storage order, as "row [start, end)".
        template <class LevelCellArray>
        std::vector<std::string> intervals_of(const LevelCellArray& lca)
        {
            std::vector<std::string> intervals;
            for_each_interval(lca,
                              [&](std::size_t, const auto& interval, const auto& index)
                              {
                                  std::string row;
                                  for (std::size_t d = 0; d + 1 < LevelCellArray::dim; ++d)
                                  {
                                      row += fmt::format("{}{}", d == 0 ? "" : ", ", index[d]);
                                  }
                                  intervals.push_back(fmt::format("row ({}) [{}, {})", row, interval.start, interval.end));
                              });
            return intervals;
        }

        // The first interval that differs between two cell arrays: none when they hold the same cells.
        template <class CellArray>
        std::optional<std::string> first_difference(const CellArray& actual, const CellArray& expected)
        {
            for (std::size_t level = 0; level <= CellArray::max_size; ++level)
            {
                if (actual[level] == expected[level])
                {
                    continue;
                }
                const auto got    = intervals_of(actual[level]);
                const auto wanted = intervals_of(expected[level]);
                std::size_t k     = 0;
                while (k < got.size() && k < wanted.size() && got[k] == wanted[k])
                {
                    ++k;
                }
                return fmt::format("level {}, interval {}: expected {}, got {}",
                                   level,
                                   k,
                                   k < wanted.size() ? wanted[k] : "none",
                                   k < got.size() ? got[k] : "none");
            }
            return std::nullopt;
        }

        // What differs between two meshes: their cell arrays, those of the copies of the neighbours and
        // the plans of the exchanges, with the first interval that differs in each array. Empty when
        // they are the same.
        template <class Mesh, class ReferenceMesh>
        std::string differences(const Mesh& mesh, const ReferenceMesh& reference)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            std::string what;
            const auto compare = [&](const std::string& name, const auto& actual, const auto& expected)
            {
                if (const auto difference = first_difference(actual, expected))
                {
                    what += fmt::format("\n  {}: {}", name, *difference);
                }
            };
            for (std::size_t id = 0; id < static_cast<std::size_t>(mesh_id_t::count); ++id)
            {
                const auto mesh_id = static_cast<mesh_id_t>(id);
                compare(fmt::format("{}", mesh_id), mesh[mesh_id], reference[mesh_id]);
            }
            compare("union", mesh.get_union(), reference.get_union());
            if (mesh.mpi_neighbourhood().size() != reference.mpi_neighbourhood().size())
            {
                return what
                     + fmt::format("\n  neighbourhood: expected {} ranks, got {}",
                                   reference.mpi_neighbourhood().size(),
                                   mesh.mpi_neighbourhood().size());
            }
            for (std::size_t k = 0; k < mesh.mpi_neighbourhood().size(); ++k)
            {
                const auto& theirs = mesh.mpi_neighbourhood()[k];
                const auto& ref    = reference.mpi_neighbourhood()[k];
                if (theirs.rank != ref.rank)
                {
                    what += fmt::format("\n  neighbour {}: expected rank {}, got {}", k, ref.rank, theirs.rank);
                    continue;
                }
                for (std::size_t id = 0; id < static_cast<std::size_t>(mesh_id_t::count); ++id)
                {
                    const auto mesh_id = static_cast<mesh_id_t>(id);
                    compare(fmt::format("neighbour {} {}", theirs.rank, mesh_id), theirs.mesh[mesh_id], ref.mesh[mesh_id]);
                }
            }
            if (!(mesh.exchange_plan() == reference.exchange_plan()))
            {
                what += "\n  exchange plan";
            }
            return what;
        }

        // The cells of `mesh` refined or coarsened at random, then graduated.
        template <class Mesh>
        auto random_adaptation(const Mesh& mesh, std::uint64_t seed, double p_refine, double p_coarsen)
        {
            constexpr std::size_t dim = Mesh::dim;
            using mesh_id_t           = typename Mesh::mesh_id_t;
            using index_t             = std::array<int, dim>;
            const auto& current       = mesh[mesh_id_t::cells];

            std::set<std::pair<std::size_t, index_t>> present;
            for_each_cell(current,
                          [&](const auto& cell)
                          {
                              index_t index;
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  index[d] = cell.indices[d];
                              }
                              present.insert({cell.level, index});
                          });
            typename Mesh::cl_type cl(current.origin_point(), current.scaling_factor());
            const auto add = [&](std::size_t level, const index_t& index)
            {
                xt::xtensor_fixed<int, xt::xshape<dim - 1>> yz;
                for (std::size_t d = 1; d < dim; ++d)
                {
                    yz[d - 1] = index[d];
                }
                cl[level][yz].add_interval({index[0], index[0] + 1});
            };
            const auto child = [](const index_t& parent, std::size_t k)
            {
                index_t c;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    c[d] = (2 * parent[d]) + static_cast<int>((k >> d) & 1U);
                }
                return c;
            };
            for (const auto& [level, index] : present)
            {
                index_t parent;
                for (std::size_t d = 0; d < dim; ++d)
                {
                    parent[d] = index[d] >> 1;
                }
                // the siblings are coarsened together, by the first of them
                bool siblings = level > mesh.min_level();
                for (std::size_t k = 0; k < (std::size_t{1} << dim) && siblings; ++k)
                {
                    siblings = present.contains({level, child(parent, k)});
                }
                if (siblings && draw<dim>(seed + 1, level - 1, parent) < p_coarsen)
                {
                    if (index == child(parent, 0))
                    {
                        add(level - 1, parent);
                    }
                }
                else if (level < mesh.max_level() && draw<dim>(seed, level, index) < p_refine)
                {
                    for (std::size_t k = 0; k < (std::size_t{1} << dim); ++k)
                    {
                        add(level + 1, child(index, k));
                    }
                }
                else
                {
                    add(level, index);
                }
            }
            typename Mesh::ca_type ca{cl, false};
            make_graduation(ca,
                            mesh.domain_pyramid(),
                            mesh.mpi_neighbourhood(),
                            mesh.periodicity(),
                            mesh.graduation_width(),
                            mesh.max_stencil_radius(),
                            mesh.neighbourhood_scope());
            return ca;
        }

        // How the domain is shared between the ranks.
        enum class Layout
        {
            partition, // the partition samurai makes of a box
            boxes      // a unit box per rank, the ranks along x
        };

        struct Case
        {
            Layout layout;
            int max_stencil_radius;
            std::size_t graduation_width;
            std::size_t min_level;
            std::size_t max_level;
            std::size_t iterations;
        };

        // Builds random meshes with MRMesh and with EveryExpressionMRMesh, adapting each from the
        // previous one, and checks that they are the same.
        template <std::size_t dim, int prediction_radius>
        void check_against_every_expression(const Case& c, const std::array<bool, dim>& periodic, std::uint64_t seed)
        {
            mpi::communicator world;
            auto config = mesh_config<dim, prediction_radius>()
                              .min_level(c.min_level)
                              .max_level(c.max_level)
                              .max_stencil_radius(c.max_stencil_radius)
                              .graduation_width(c.graduation_width)
                              .periodic(periodic)
                              .disable_args_parse();
            if (c.max_stencil_radius == 1)
            {
                config.disable_minimal_ghost_width();
            }
            using config_t    = decltype(config);
            using mesh_t      = MRMesh<config_t>;
            using reference_t = EveryExpressionMRMesh<config_t>;
            using ca_t        = typename mesh_t::ca_type;

            xt::xtensor_fixed<double, xt::xshape<dim>> lo;
            lo.fill(0.);
            mesh_t mesh;
            reference_t reference;
            if (c.layout == Layout::partition)
            {
                xt::xtensor_fixed<double, xt::xshape<dim>> hi;
                hi.fill(1.);
                const Box<double, dim> box(lo, hi);
                mesh      = mra::make_mesh(box, config);
                reference = reference_t(box, detail::mr_mesh_config(config));
            }
            else
            {
                // the unit box of this rank, at the level halfway between min_level and max_level, the
                // ranks along x
                xt::xtensor_fixed<double, xt::xshape<dim>> corner;
                corner.fill(0.);
                corner[0]               = static_cast<double>(world.rank());
                const std::size_t start = (c.min_level + c.max_level) / 2;
                ca_t cells;
                for (std::size_t level = 0; level <= ca_t::max_size; ++level)
                {
                    cells[level].set_origin_point(lo);
                    cells[level].set_scaling_factor(1.);
                }
                cells[start] = {start, Box<double, dim>(corner, corner + 1.), lo, 0.05, 1.};
                mesh         = mra::make_mesh(cells, config);
                reference    = reference_t(cells, detail::mr_mesh_config(config));
                // the domain is the union of the boxes
                mesh.box_like();
                reference.box_like();
                mesh      = mesh_t(cells, mesh);
                reference = reference_t(cells, reference);
            }

            // The reach is the conservative bound that ghost_reach() documents, without the prediction
            // ghosts on a uniform mesh, which has none. A longer reach would give the same meshes and
            // skip fewer expressions: the comparison below does not see it.
            const long long prediction_reach = c.min_level == c.max_level ? 0 : 4LL * prediction_radius;
            EXPECT_EQ(mesh.ghost_reach(), (2LL * c.max_stencil_radius) + prediction_reach + 4);

            std::size_t meshes_with_neighbours = 0;
            for (std::size_t it = 0; it < c.iterations; ++it)
            {
                const auto cells = random_adaptation(mesh, seed + (1000 * it), 0.15, 0.3);
                mesh_t adapted(cells, mesh);
                reference_t adapted_reference(cells, reference);

                const std::string what = differences(adapted, adapted_reference);
                EXPECT_TRUE(what.empty()) << "iteration " << it << ", rank " << world.rank() << " differs in:" << what;
                EXPECT_TRUE_ALL_RANKS(what.empty());
                meshes_with_neighbours += adapted.mpi_neighbourhood().empty() ? 0U : 1U;

                mesh.swap(adapted);
                reference.swap(adapted_reference);
            }
            // with several ranks, the neighbours are part of what is checked
            if (world.size() > 1)
            {
                EXPECT_TRUE_ALL_RANKS(meshes_with_neighbours > 0);
            }
        }

        template <std::size_t dim, int prediction_radius = 1>
        void check_periodicities(const Case& c, const std::vector<std::array<bool, dim>>& periodicities, std::uint64_t seed)
        {
            for (const auto& periodic : periodicities)
            {
                std::string directions;
                for (const bool p : periodic)
                {
                    directions += p ? "1" : "0";
                }
                SCOPED_TRACE(fmt::format("layout {}, periodic {}, max stencil radius {}, prediction stencil radius {}, graduation width {}, "
                                         "levels {} to {}, seed {}",
                                         c.layout == Layout::partition ? "partition" : "boxes",
                                         directions,
                                         c.max_stencil_radius,
                                         prediction_radius,
                                         c.graduation_width,
                                         c.min_level,
                                         c.max_level,
                                         seed));
                check_against_every_expression<dim, prediction_radius>(c, periodic, seed);
            }
        }

        // A half-open interval [start, end) at one level of a 1D mesh.
        struct Cells1D
        {
            std::size_t level;
            int start;
            int end;
        };

        // The cells of a 1D mesh of levels 3 and 4.
        CellArray<1> cells_1d(const std::vector<Cells1D>& intervals)
        {
            CellList<1> cl;
            for (const auto& interval : intervals)
            {
                cl[interval.level][{}].add_interval({interval.start, interval.end});
            }
            return CellArray<1>{cl, false};
        }

        // Stencil radius 1 and prediction stencil radius 1, between levels 3 and 4: the ghosts are few
        // enough to be worked out by hand.
        auto coarse_fine_config(bool periodic)
        {
            return mesh_config<1>()
                .min_level(3)
                .max_level(4)
                .max_stencil_radius(1)
                .graduation_width(1)
                .periodic(std::array<bool, 1>{periodic})
                .disable_minimal_ghost_width()
                .disable_args_parse();
        }

        // Checks one cell array of a mesh against the cells expected.
        template <class CellArray>
        void expect_cells(const CellArray& actual, const std::vector<Cells1D>& expected)
        {
            const auto difference = first_difference(actual, cells_1d(expected));
            EXPECT_FALSE(difference.has_value()) << difference.value_or("");
            EXPECT_TRUE_ALL_RANKS(!difference.has_value());
        }

        class update_sub_mesh : public samurai_test::MpiTest
        {
        };
    }

    // Two ranks, the coarse cells on rank 0 and the fine ones on rank 1. The domain is [0, 16) at level 3.
    //
    // level 4                    |-|-|-|-|-|-|-|-|   [16, 32)   rank 1
    // level 3    |---|---|---|---|                   [0, 8)     rank 0
    TEST_F(update_sub_mesh, coarse_fine_interface_between_two_ranks)
    {
        const mpi::communicator world;
        if (world.size() != 2)
        {
            GTEST_SKIP() << "the ghosts are those of two ranks";
        }
        using mesh_id_t  = MRMeshId;
        const auto cells = world.rank() == 0 ? cells_1d({
                                                   {3, 0, 8}
        })
                                             : cells_1d({{4, 16, 32}});
        const auto mesh  = mra::make_mesh(cells, coarse_fine_config(false));

        if (world.rank() == 0)
        {
            expect_cells(mesh[mesh_id_t::cells_and_ghosts],
                         {
                             {3, -1, 9}
            });
            expect_cells(mesh[mesh_id_t::reference],
                         {
                             {1, -1, 3 }, // prediction of the own cells, [0, 2) expanded by 1
                             {2, -1, 5 }, // prediction of the own cells and ghosts, within 1 cell of the subdomain
                             {3, -1, 9 }, // the own cells and their scheme ghosts
                             {4, 15, 17}  // scheme ghosts at the interface, from the cells of rank 1
            });
        }
        else
        {
            expect_cells(mesh[mesh_id_t::cells_and_ghosts],
                         {
                             {4, 15, 33}
            });
            expect_cells(mesh[mesh_id_t::reference],
                         {
                             {1, 2,  3 }, // prediction of the cells of rank 0, in this subdomain
                             {2, 3,  9 }, // prediction of the own cells, [4, 8) expanded by 1
                             {3, 7,  17}, // prediction of the own cells and ghosts
                             {4, 15, 33}  // the own cells and their scheme ghosts
            });
        }
    }

    // One rank, the same cells in a periodic domain: the coarse cells touch the fine ones through the
    // wrap too.
    TEST_F(update_sub_mesh, coarse_fine_interface_through_the_period)
    {
        const mpi::communicator world;
        if (world.size() != 1)
        {
            GTEST_SKIP() << "the ghosts are those of one rank";
        }
        using mesh_id_t  = MRMeshId;
        const auto cells = cells_1d({
            {3, 0,  8 },
            {4, 16, 32}
        });
        const auto mesh  = mra::make_mesh(cells, coarse_fine_config(true));
        expect_cells(mesh[mesh_id_t::cells_and_ghosts],
                     {
                         {3, -1, 9 },
                         {4, 15, 33}
        });
        expect_cells(mesh[mesh_id_t::reference],
                     {
                         {1, -1, 4 }, // [-1, 3) from the own cells, 3 from their image
                         {2, -1, 9 }, // [-1, 6) from the coarse cells, [3, 9) from the fine ones
                         {3, -1, 17}, // [6, 17) from the fine cells, [15, 17) from the image of the coarse ones
                         {4, -1, 1 }, // from the image of the fine cells
                         {4, 15, 33}
        });
    }

    // The filter keeps what is near and skips what is far: the fine cells, in the middle of a periodic
    // domain, are far from every periodic face, the coarse ones touch them.
    TEST_F(update_sub_mesh, filter_skips_the_images_of_far_cells)
    {
        const mpi::communicator world;
        // 256 cells of level 8 along each direction, the block [120, 136)^2 refined to level 9
        constexpr std::size_t coarse = 8;
        auto config                  = mesh_config<2>().min_level(coarse).max_level(coarse + 1).periodic(true).disable_args_parse();
        const auto uniform           = mra::make_mesh(Box<double, 2>({0., 0.}, {1., 1.}), mesh_config(config).max_level(coarse));
        CellList<2> cl(uniform.origin_point(), uniform.scaling_factor());
        for_each_cell(uniform[MRMeshId::cells],
                      [&](const auto& cell)
                      {
                          const auto i = cell.indices[0];
                          const auto j = cell.indices[1];
                          if (i >= 120 && i < 136 && j >= 120 && j < 136)
                          {
                              cl[coarse + 1][{2 * j}].add_interval({2 * i, 2 * i + 2});
                              cl[coarse + 1][{2 * j + 1}].add_interval({2 * i, 2 * i + 2});
                          }
                          else
                          {
                              cl[coarse][{j}].add_point(i);
                          }
                      });
        const auto mesh = mra::make_mesh(cl, config);
        const detail::GhostReachFilter filter(mesh, mesh.ghost_reach());
        const auto directions = detail::periodic_directions(mesh);
        ASSERT_EQ(directions.size(), 8U);

        bool fine_images_skipped = true;
        bool coarse_image_kept   = false;
        for (const auto& direction : directions)
        {
            // the directions are given at the finest level
            const DirectionVector<2> fine_shift   = direction;
            const DirectionVector<2> coarse_shift = direction >> 1;
            fine_images_skipped                   = fine_images_skipped && !filter.own_cells_reach(coarse + 1, fine_shift);
            coarse_image_kept                     = coarse_image_kept || filter.own_cells_reach(coarse, coarse_shift);
            for (std::size_t k = 0; k < mesh.mpi_neighbourhood().size(); ++k)
            {
                fine_images_skipped = fine_images_skipped && !filter.neighbour_cells_reach(k, coarse + 1, fine_shift);
                coarse_image_kept   = coarse_image_kept || filter.neighbour_cells_reach(k, coarse, coarse_shift);
            }
        }
        EXPECT_TRUE_ALL_RANKS(fine_images_skipped);
        EXPECT_TRUE(mpi::all_reduce(world, coarse_image_kept, std::logical_or<bool>()));
    }

    // The search of the neighbours and the margin of the exchanges use the reach that the mesh defines.
    TEST_F(update_sub_mesh, neighbours_are_found_within_the_reach_of_the_mesh)
    {
        const mpi::communicator world;
        const auto config = detail::mr_mesh_config(mesh_config<1>().min_level(8).max_level(8).disable_args_parse());
        const Box<double, 1> box({0.}, {1.});

        const MRMesh<std::decay_t<decltype(config)>> mesh(box, config);
        const FarReachMesh<std::decay_t<decltype(config)>> far_reach_mesh(box, config);

        // each rank holds at least 64 cells: without the longer reach, only the next ranks are neighbours
        EXPECT_TRUE_ALL_RANKS(mesh.mpi_neighbourhood().size() <= 2);
        EXPECT_EQ(far_reach_mesh.mpi_neighbourhood().size(), static_cast<std::size_t>(world.size() - 1));
        EXPECT_EQ(far_reach_mesh.ghost_reach(), far_reach_mesh.reach);
        EXPECT_GE(far_reach_mesh.neighbourhood_margin(), far_reach_mesh.reach);
        EXPECT_GT(far_reach_mesh.ghost_physical_reach(), mesh.ghost_physical_reach());
    }

    // The ghosts are built from what the filter keeps: with a filter that skips everything, the mesh of
    // coarse_fine_interface_through_the_period loses the ghosts that the periodic images give.
    TEST_F(update_sub_mesh, skipped_cells_give_no_ghost)
    {
        const mpi::communicator world;
        if (world.size() != 1)
        {
            GTEST_SKIP() << "without the ghosts the neighbours give, the ranks disagree on their exchanges and abort";
        }
        const auto cells  = cells_1d({
            {3, 0,  8 },
            {4, 16, 32}
        });
        const auto config = coarse_fine_config(true);
        const NoExpressionMRMesh<std::decay_t<decltype(config)>> mesh(cells, detail::mr_mesh_config(config));
        expect_cells(mesh[MRMeshId::reference],
                     {
                         {1, -1, 3 },
                         {2, -1, 9 },
                         {3, -1, 17},
                         {4, 15, 33}
        });
    }

    TEST_F(update_sub_mesh, same_ghosts_as_every_expression_1d)
    {
        const std::vector<std::array<bool, 1>> periodicities{{false}, {true}};
        for (const int radius : {1, 2})
        {
            check_periodicities<1>({.layout             = Layout::partition,
                                    .max_stencil_radius = radius,
                                    .graduation_width   = 1,
                                    .min_level          = 2,
                                    .max_level          = 9,
                                    .iterations         = 4},
                                   periodicities,
                                   11);
            check_periodicities<1>(
                {.layout = Layout::boxes, .max_stencil_radius = radius, .graduation_width = 2, .min_level = 2, .max_level = 9, .iterations = 4},
                periodicities,
                12);
        }
    }

    TEST_F(update_sub_mesh, same_ghosts_as_every_expression_2d)
    {
        const std::vector<std::array<bool, 2>> periodicities{
            {false, false},
            {true,  false},
            {true,  true }
        };
        for (const int radius : {1, 2, 3})
        {
            check_periodicities<2>({.layout             = Layout::partition,
                                    .max_stencil_radius = radius,
                                    .graduation_width   = 1,
                                    .min_level          = 2,
                                    .max_level          = 7,
                                    .iterations         = 3},
                                   periodicities,
                                   21);
            check_periodicities<2>(
                {.layout = Layout::boxes, .max_stencil_radius = radius, .graduation_width = 2, .min_level = 2, .max_level = 8, .iterations = 3},
                periodicities,
                22);
        }
    }

    TEST_F(update_sub_mesh, same_ghosts_as_every_expression_3d)
    {
        const std::vector<std::array<bool, 3>> periodicities{
            {false, false, false},
            {true,  false, true },
            {true,  true,  true }
        };
        for (const int radius : {1, 2})
        {
            check_periodicities<3>({.layout             = Layout::partition,
                                    .max_stencil_radius = radius,
                                    .graduation_width   = 1,
                                    .min_level          = 2,
                                    .max_level          = 5,
                                    .iterations         = 2},
                                   periodicities,
                                   31);
        }
    }

    // The prediction ghosts reach farther with a larger prediction stencil.
    TEST_F(update_sub_mesh, same_ghosts_as_every_expression_with_prediction_radius_2)
    {
        const std::vector<std::array<bool, 2>> periodicities{
            {false, false},
            {true,  true }
        };
        for (const int radius : {1, 2})
        {
            check_periodicities<2, 2>({.layout             = Layout::partition,
                                       .max_stencil_radius = radius,
                                       .graduation_width   = 2,
                                       .min_level          = 2,
                                       .max_level          = 7,
                                       .iterations         = 3},
                                      periodicities,
                                      41);
            check_periodicities<2, 2>(
                {.layout = Layout::boxes, .max_stencil_radius = radius, .graduation_width = 2, .min_level = 2, .max_level = 8, .iterations = 3},
                periodicities,
                42);
        }
    }

    // On a uniform mesh there is no prediction ghost, and the reach is shorter.
    TEST_F(update_sub_mesh, same_ghosts_as_every_expression_on_a_uniform_mesh)
    {
        const std::vector<std::array<bool, 2>> periodicities{
            {false, false},
            {true,  false},
            {true,  true }
        };
        for (const int radius : {1, 2, 3})
        {
            check_periodicities<2>({.layout             = Layout::partition,
                                    .max_stencil_radius = radius,
                                    .graduation_width   = 1,
                                    .min_level          = 6,
                                    .max_level          = 6,
                                    .iterations         = 1},
                                   periodicities,
                                   51);
        }
    }
}
