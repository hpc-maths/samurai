// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// MRMesh::update_sub_mesh_impl traverses a set expression on the cells of a neighbour, or on a
// periodic image of cells, only if the box of these cells comes within the ghost reach of the box of
// the subdomain. These tests build the same meshes with a reference that traverses every one of them,
// under random refinement and coarsening, and check that every cell array is the same.

#include <array>
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/mpi/collectives.hpp>
#include <fmt/format.h>
#include <gtest/gtest.h>

#include <samurai/algorithm/graduation.hpp>
#include <samurai/box.hpp>
#include <samurai/mr/mesh.hpp>

#include "mpi_test_utils.hpp"

namespace samurai
{
    template <class Config>
    class EveryExpressionMRMesh;

    template <class Config>
    struct get_mesh_id<EveryExpressionMRMesh<Config>>
    {
        using type = MRMeshId;
    };

    // A multiresolution mesh whose ghosts are built by traversing every set expression of the cells of
    // the neighbours and of the periodic images, and by projecting the subdomain from its finest level
    // in each of them: the reference the box test of MRMesh is checked against.
    template <class Config>
    class EveryExpressionMRMesh : public Mesh_base<EveryExpressionMRMesh<Config>, Config>
    {
      public:

        using base_type = Mesh_base<EveryExpressionMRMesh<Config>, Config>;
        using self_type = EveryExpressionMRMesh<Config>;
        using config_t  = Config;
        using mesh_id_t = typename base_type::mesh_id_t;
        using cl_type   = typename base_type::cl_type;
        using lcl_type  = typename base_type::lcl_type;
        using ca_type   = typename base_type::ca_type;

        static constexpr std::size_t dim = config_t::dim;

        using base_type::max_stencil_radius;

        EveryExpressionMRMesh() = default;

        EveryExpressionMRMesh(const Box<double, dim>& b, const config_t& config)
            : base_type(b, config)
        {
        }

        EveryExpressionMRMesh(const ca_type& ca, const config_t& config)
            : base_type(ca, config)
        {
        }

        EveryExpressionMRMesh(const ca_type& ca, const self_type& ref_mesh)
            : base_type(ca, ref_mesh)
        {
        }

        void update_sub_mesh_impl()
        {
            cl_type cell_list(this->origin_point(), this->scaling_factor());

            for_each_interval(this->cells()[mesh_id_t::cells],
                              [&](std::size_t level, const auto& interval, const auto& index_yz)
                              {
                                  lcl_type& lcl = cell_list[level];
                                  static_nested_loop<dim - 1>(-max_stencil_radius(),
                                                              max_stencil_radius() + 1,
                                                              [&](auto stencil)
                                                              {
                                                                  auto index = xt::eval(index_yz + stencil);
                                                                  lcl[index].add_interval({interval.start - max_stencil_radius(),
                                                                                           interval.end + max_stencil_radius()});
                                                              });
                              });
            this->cells()[mesh_id_t::cells_and_ghosts] = {cell_list, false};

            for (auto& neighbour : this->mpi_neighbourhood())
            {
                for_each_level(neighbour.mesh[mesh_id_t::cells],
                               [&](std::size_t level)
                               {
                                   lcl_type& lcl = cell_list[level];
                                   auto set      = intersection(nestedExpand(neighbour.mesh[mesh_id_t::cells][level], max_stencil_radius()),
                                                           nestedExpand(this->subdomain(level), max_stencil_radius()));
                                   set(
                                       [&](const auto& interval, const auto& index)
                                       {
                                           lcl[index].add_interval(interval);
                                       });
                               });
            }

            std::vector<DirectionVector<dim>> directions;
            if (this->is_periodic())
            {
                std::array<int, dim> nb_cells_finest_level;
                const auto min_indices = this->domain_min_indices();
                const auto max_indices = this->domain_max_indices();
                for (std::size_t d = 0; d != max_indices.size(); ++d)
                {
                    nb_cells_finest_level[d] = max_indices[d] - min_indices[d];
                }
                directions = detail::get_periodic_directions(nb_cells_finest_level, 0, this->periodicity());
            }

            auto add_periodic_cells = [&](const auto& subset, auto level)
            {
                lcl_type& lcl     = cell_list[level];
                const int delta_l = int(this->domain().level() - level);
                for (const auto& d : directions)
                {
                    auto set = intersection(nestedExpand(translate(subset, d >> delta_l), max_stencil_radius()),
                                            nestedExpand(this->subdomain(level), max_stencil_radius()));
                    set(
                        [&](const auto& interval, const auto& index)
                        {
                            lcl[index].add_interval(interval);
                        });
                }
            };
            for_each_level(this->cells()[mesh_id_t::cells],
                           [&](std::size_t level)
                           {
                               add_periodic_cells(this->cells()[mesh_id_t::cells][level], level);
                           });
            for (auto& neighbour : this->mpi_neighbourhood())
            {
                for_each_level(neighbour.mesh[mesh_id_t::cells],
                               [&](std::size_t level)
                               {
                                   add_periodic_cells(neighbour.mesh[mesh_id_t::cells][level], level);
                               });
            }

            if (this->max_level() != this->min_level())
            {
                constexpr auto pred_radius = config_t::prediction_stencil_radius;

                auto add_prediction_ghosts = [&](std::size_t level, auto&& cells_below, auto&& cells_and_ghosts_below)
                {
                    if (level >= 1)
                    {
                        lcl_type& lcl_m1 = cell_list[level - 1];
                        cells_and_ghosts_below(level - 1)(
                            [&](const auto& interval, const auto& index_yz)
                            {
                                lcl_m1[index_yz].add_interval(interval);
                            });
                    }
                    if (level >= 2)
                    {
                        lcl_type& lcl_m2 = cell_list[level - 2];
                        cells_below(level - 2)(
                            [&](const auto& interval, const auto& index_yz)
                            {
                                lcl_m2[index_yz].add_interval(interval);
                            });
                    }
                };
                // the prediction ghosts that the periodic images `cells` and `cells_and_ghosts` at `level`
                // give in the subdomain, projected from its finest level
                auto add_prediction_ghosts_in_subdomain = [&](std::size_t level, const auto& cells, const auto& cells_and_ghosts)
                {
                    add_prediction_ghosts(
                        level,
                        [&](std::size_t coarse_level)
                        {
                            return intersection(nestedExpand(cells.on(coarse_level), pred_radius), self(this->subdomain()).on(coarse_level));
                        },
                        [&](std::size_t coarse_level)
                        {
                            return intersection(nestedExpand(cells_and_ghosts.on(coarse_level), pred_radius),
                                                self(this->subdomain()).on(coarse_level));
                        });
                };

                for_each_level(
                    this->cells()[mesh_id_t::cells],
                    [&](std::size_t level)
                    {
                        add_prediction_ghosts(
                            level,
                            [&](std::size_t coarse_level)
                            {
                                return nestedExpand(self(this->cells()[mesh_id_t::cells][level]).on(coarse_level), pred_radius);
                            },
                            [&](std::size_t coarse_level)
                            {
                                return intersection(
                                    nestedExpand(self(this->cells()[mesh_id_t::cells_and_ghosts][level]).on(coarse_level), pred_radius),
                                    nestedExpand(self(this->subdomain()).on(coarse_level), pred_radius));
                            });
                        const int delta_l = int(this->domain().level() - level);
                        for (const auto& d : directions)
                        {
                            add_prediction_ghosts_in_subdomain(level,
                                                               translate(this->cells()[mesh_id_t::cells][level], d >> delta_l),
                                                               translate(this->cells()[mesh_id_t::cells_and_ghosts][level], d >> delta_l));
                        }
                    });

                this->update_meshid_neighbour(mesh_id_t::cells_and_ghosts);
                for (auto& neighbour : this->mpi_neighbourhood())
                {
                    for_each_level(neighbour.mesh[mesh_id_t::cells],
                                   [&](std::size_t level)
                                   {
                                       const auto& cells            = neighbour.mesh[mesh_id_t::cells][level];
                                       const auto& cells_and_ghosts = neighbour.mesh[mesh_id_t::cells_and_ghosts][level];
                                       add_prediction_ghosts(
                                           level,
                                           [&](std::size_t coarse_level)
                                           {
                                               return intersection(nestedExpand(self(cells).on(coarse_level), pred_radius),
                                                                   self(this->subdomain()).on(coarse_level));
                                           },
                                           [&](std::size_t coarse_level)
                                           {
                                               // and, outside the domain, those within the prediction radius of
                                               // the subdomain
                                               return intersection(
                                                   nestedExpand(self(cells_and_ghosts).on(coarse_level), pred_radius),
                                                   union_(self(this->subdomain()).on(coarse_level),
                                                          difference(nestedExpand(self(this->subdomain()).on(coarse_level), pred_radius),
                                                                     this->domain(coarse_level))));
                                           });
                                       const int delta_l = int(this->domain().level() - level);
                                       for (const auto& d : directions)
                                       {
                                           add_prediction_ghosts_in_subdomain(level,
                                                                              translate(cells, d >> delta_l),
                                                                              translate(cells_and_ghosts, d >> delta_l));
                                       }
                                   });
                }

                this->cells()[mesh_id_t::reference] = {cell_list, false};

                for_each_level(this->cells()[mesh_id_t::reference],
                               [&](auto level)
                               {
                                   lcl_type& lcl = cell_list[level + 1];
                                   lcl_type lcl_proj{level};
                                   auto expr = intersection(this->cells()[mesh_id_t::reference][level], this->get_union()[level]);
                                   expr(
                                       [&](const auto& interval, const auto& index_yz)
                                       {
                                           static_nested_loop<dim - 1, 0, 2>(
                                               [&](auto s)
                                               {
                                                   lcl[(index_yz << 1) + s].add_interval(interval << 1);
                                               });
                                           lcl_proj[index_yz].add_interval(interval);
                                       });
                                   this->cells()[mesh_id_t::reference][level + 1] = lcl;
                                   this->cells()[mesh_id_t::proj_cells][level]    = lcl_proj;
                               });
            }
            this->cells()[mesh_id_t::reference] = {cell_list, false};
        }
    };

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

        template <class CellArray>
        bool same_cells(const CellArray& a, const CellArray& b)
        {
            for (std::size_t level = 0; level <= CellArray::max_size; ++level)
            {
                if (!(a[level] == b[level]))
                {
                    return false;
                }
            }
            return true;
        }

        // What differs between two meshes: their cell arrays, those of the copies of the neighbours and
        // the plans of the exchanges. Empty when they are the same.
        template <class Mesh, class ReferenceMesh>
        std::string differences(const Mesh& mesh, const ReferenceMesh& reference)
        {
            using mesh_id_t = typename Mesh::mesh_id_t;
            std::string what;
            for (std::size_t id = 0; id < static_cast<std::size_t>(mesh_id_t::count); ++id)
            {
                if (!same_cells(mesh[static_cast<mesh_id_t>(id)], reference[static_cast<mesh_id_t>(id)]))
                {
                    what += " " + fmt::format("{}", static_cast<mesh_id_t>(id));
                }
            }
            if (!same_cells(mesh.get_union(), reference.get_union()))
            {
                what += " union";
            }
            if (mesh.mpi_neighbourhood().size() != reference.mpi_neighbourhood().size())
            {
                return what + " neighbourhood";
            }
            for (std::size_t k = 0; k < mesh.mpi_neighbourhood().size(); ++k)
            {
                const auto& theirs = mesh.mpi_neighbourhood()[k];
                const auto& ref    = reference.mpi_neighbourhood()[k];
                for (std::size_t id = 0; id < static_cast<std::size_t>(mesh_id_t::count); ++id)
                {
                    if (theirs.rank != ref.rank || !same_cells(theirs.mesh[static_cast<mesh_id_t>(id)], ref.mesh[static_cast<mesh_id_t>(id)]))
                    {
                        what += fmt::format(" neighbour {} {}", theirs.rank, static_cast<mesh_id_t>(id));
                    }
                }
            }
            if (!(mesh.exchange_plan() == reference.exchange_plan()))
            {
                what += " exchange plan";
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
        template <std::size_t dim>
        void check_against_every_expression(const Case& c, const std::array<bool, dim>& periodic, std::uint64_t seed)
        {
            mpi::communicator world;
            auto config = mesh_config<dim>()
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

            std::size_t meshes_with_neighbours = 0;
            for (std::size_t it = 0; it < c.iterations; ++it)
            {
                const auto cells = random_adaptation(mesh, seed + (1000 * it), 0.15, 0.3);
                mesh_t adapted(cells, mesh);
                reference_t adapted_reference(cells, reference);

                const std::string what = differences(adapted, adapted_reference);
                EXPECT_TRUE(what.empty()) << "iteration " << it << ", rank " << world.rank() << ": differs in" << what;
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

        template <std::size_t dim>
        void check_periodicities(const Case& c, const std::vector<std::array<bool, dim>>& periodicities, std::uint64_t seed)
        {
            for (const auto& periodic : periodicities)
            {
                std::string directions;
                for (const bool p : periodic)
                {
                    directions += p ? "1" : "0";
                }
                SCOPED_TRACE(fmt::format("layout {}, periodic {}, max stencil radius {}, graduation width {}, seed {}",
                                         c.layout == Layout::partition ? "partition" : "boxes",
                                         directions,
                                         c.max_stencil_radius,
                                         c.graduation_width,
                                         seed));
                check_against_every_expression<dim>(c, periodic, seed);
            }
        }

        class update_sub_mesh : public samurai_test::MpiTest
        {
        };
    }

    TEST_F(update_sub_mesh, same_ghosts_as_every_expression_1d)
    {
        const std::vector<std::array<bool, 1>> periodicities{{false}, {true}};
        for (const int radius : {1, 2})
        {
            check_periodicities<1>({Layout::partition, radius, 1, 2, 9, 4}, periodicities, 11);
            check_periodicities<1>({Layout::boxes, radius, 2, 2, 9, 4}, periodicities, 12);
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
            check_periodicities<2>({Layout::partition, radius, 1, 2, 7, 3}, periodicities, 21);
            check_periodicities<2>({Layout::boxes, radius, 2, 2, 8, 3}, periodicities, 22);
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
            check_periodicities<3>({Layout::partition, radius, 1, 2, 5, 2}, periodicities, 31);
        }
    }
}
