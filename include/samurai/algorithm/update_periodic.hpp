// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cassert>
#include <cstring>
#include <iterator>
#include <span>
#include <vector>

#include <xtensor/containers/xfixed.hpp>

#include "../algorithm.hpp"
#include "../mpi/exchange_plan.hpp"
#include "../periodic_bands.hpp"
#include "../tables/entry_table.hpp"

using namespace xt::placeholders;

#ifdef SAMURAI_WITH_MPI
#include <boost/mpi.hpp>
namespace mpi = boost::mpi;
#endif

namespace samurai
{
    namespace detail
    {
        // The periodic ghosts of `level` in the direction d whose image this
        // rank holds: at[0] is the row of ghosts, at[1] the row of their images.
        struct periodic_copies
        {
            using entry_type = Rows<2>;

            std::size_t level;
            std::size_t d;

            template <class Mesh, class Emit>
            void produce(const Mesh& mesh, Emit& emit) const
            {
                const auto& ref = mesh[Mesh::mesh_id_t::reference];
                const PeriodicBands<Mesh> bands(mesh, level, d);
                bands.for_each_ghost_with_image_in(
                    ref,
                    [&](const auto& i, const auto& index, const auto& i_image, const auto& index_image)
                    {
                        emit(entry_type{
                            i.size(),
                            {memory_offset(mesh, {level, i.start, index}), memory_offset(mesh, {level, i_image.start, index_image})}
                        });
                    });
            }
        };

#ifdef SAMURAI_WITH_MPI
        // The exchange of the periodic ghosts of `level` in the direction d of `field` (values or tags)
        // with the neighbours, from the plan of the mesh (see NeighbourExchangePlan::Exchange):
        // from_images sends the images of the ghosts of the neighbours and receives the ghosts of this
        // rank whose image a neighbour holds; !from_images sends the ghosts and receives into the
        // images. Every rank that holds the image of a ghost sends it, one neighbour after the other in
        // the order of the neighbourhood. store(to, from, n) stores the n values received from `from`
        // into `to`.
        template <class Field, class Store>
        void exchange_periodic_on_plan(Field& field, std::size_t level, std::size_t d, bool from_images, PlanMessage message, Store&& store)
        {
            using value_t            = typename Field::value_type;
            using exchange_t         = NeighbourExchangePlan::Exchange;
            constexpr std::size_t nc = Field::n_comp;
            const auto& mesh         = field.mesh();
            auto* data               = field.data();
            assert((mesh.mpi_neighbourhood().empty() || mesh.exchange_plan().recorded())
                   && "exchange_periodic_on_plan: a mesh with neighbours and without an exchange plan");

            const auto ghosts = [d](const exchange_t& exchange)
            {
                return exchange.received_periodic_ghosts[d];
            };
            const auto images = [d](const exchange_t& exchange)
            {
                return exchange.sent_periodic_images[d];
            };
            const auto pack = [&](std::span<const StorageRun> runs, value_t* out)
            {
                for (const auto& run : runs)
                {
                    out = std::copy(data + run.at * nc, data + (run.at + run.len) * nc, out);
                }
                return out;
            };
            const auto unpack = [&](std::span<const StorageRun> runs, const value_t* in)
            {
                for (const auto& run : runs)
                {
                    store(data + run.at * nc, in, run.len * nc);
                    in += run.len * nc;
                }
                return in;
            };
            PlanBuffers<value_t> buffers;
            if (from_images)
            {
                exchange_ranges_on_plan<value_t>(mesh.exchange_plan(), level, ghosts, images, message, nc, buffers, pack, unpack);
            }
            else
            {
                exchange_ranges_on_plan<value_t>(mesh.exchange_plan(), level, images, ghosts, message, nc, buffers, pack, unpack);
            }
        }
#endif
    }

    // Copies the periodic ghosts of `level` from their image, one periodic
    // direction after the other, and receives those whose image a neighbour
    // holds, from the plan of the mesh: a direction reads the ghosts that the
    // directions before it filled, at the corners. The components of a cell
    // are next to each other.
    template <class Field>
    void update_ghost_periodic(std::size_t level, Field& field)
    {
        constexpr std::size_t nc = Field::n_comp;
        const auto& mesh         = field.mesh();
        auto* data               = field.data();
        // memmove: when the domain is narrower than the ghost width, a row and
        // its image overlap.
        auto copy_images = [&](const auto& rows)
        {
            std::memmove(data + rows.at[0] * nc, data + rows.at[1] * nc, rows.len * nc * sizeof(*data));
        };
        for (std::size_t d = 0; d < Field::dim; ++d)
        {
            if (!mesh.is_periodic(d))
            {
                continue;
            }
            detail::for_each_table_entry(mesh, detail::periodic_copies{level, d}, copy_images);
#ifdef SAMURAI_WITH_MPI
            detail::exchange_periodic_on_plan(field,
                                              level,
                                              d,
                                              true,
                                              detail::PlanMessage::field_values,
                                              [](auto* to, const auto* from, std::size_t n)
                                              {
                                                  std::copy(from, from + n, to);
                                              });
#endif
        }
    }

    // Calls copy_values(i_ghosts, index_ghosts, i_cells, index_cells) for each
    // interval of periodic ghosts of `level` whose image this rank holds, one
    // periodic direction after the other, and exchanges the values of the
    // others with the neighbours.
    template <class Field, class Func>
    void iterate_over_periodic_ghosts(std::size_t level, Field& field, Func&& copy_values)
    {
        using mesh_t    = typename Field::mesh_t;
        using mesh_id_t = typename mesh_t::mesh_id_t;

        auto& mesh      = field.mesh();
        const auto& ref = mesh[mesh_id_t::reference];
#ifdef SAMURAI_WITH_MPI
        using field_value_t = typename Field::value_type;
        mpi::communicator world;
        const auto& neighbours = mesh.mpi_neighbourhood();
#endif
        for (std::size_t d = 0; d < Field::dim; ++d)
        {
            if (!mesh.is_periodic(d))
            {
                continue;
            }
            const detail::PeriodicBands<mesh_t> bands(mesh, level, d);
            bands.for_each_ghost_with_image_in(ref, copy_values);
#ifdef SAMURAI_WITH_MPI
            // These MUST be scoped to the current dimension: reusing the same
            // request vector across dimensions would call wait_all() again on
            // requests already completed in the previous dimension, which is
            // undefined for boost::mpi's serialized-vector requests and
            // corrupts the MPI request state (intermittent hangs/crashes).
            std::vector<mpi::request> req;
            req.reserve(neighbours.size());
            std::vector<std::vector<field_value_t>> field_data_out(neighbours.size());
            std::vector<field_value_t> field_data_in;

            for (std::size_t k = 0; k < neighbours.size(); ++k)
            {
                // the cells whose image is a ghost of the neighbour
                bands.for_each_ghost_of(neighbours[k].mesh[mesh_id_t::reference],
                                        [&](const auto&, const auto&, const auto& i_cells, const auto& index_cells)
                                        {
                                            const auto& field_data = field(level, i_cells, index_cells);
                                            std::copy(field_data.begin(), field_data.end(), std::back_inserter(field_data_out[k]));
                                        });
                req.push_back(world.isend(neighbours[k].rank, neighbours[k].rank, field_data_out[k]));
            }
            for (const auto& neighbour : neighbours)
            {
                world.recv(neighbour.rank, world.rank(), field_data_in);
                auto it = field_data_in.cbegin();
                // the ghosts whose image belongs to the neighbour
                bands.for_each_ghost_with_image_in(neighbour.mesh[mesh_id_t::reference],
                                                   [&](const auto& i, const auto& index, const auto&, const auto&)
                                                   {
                                                       auto ghosts  = field(level, i, index);
                                                       const auto n = std::ssize(ghosts);
                                                       std::copy(it, it + n, ghosts.begin());
                                                       it += n;
                                                   });
            }
            mpi::wait_all(req.begin(), req.end());
#endif
        }
    }

    template <class Field, class... Fields>
    void update_ghost_periodic(std::size_t level, Field& field, Fields&... other_fields)
    {
        update_ghost_periodic(level, field);
        update_ghost_periodic(level, other_fields...);
    }

    template <class Field>
    void update_ghost_periodic(Field& field)
    {
        using mesh_id_t       = typename Field::mesh_t::mesh_id_t;
        auto& mesh            = field.mesh();
        std::size_t min_level = mesh[mesh_id_t::reference].min_level();
        std::size_t max_level = mesh[mesh_id_t::reference].max_level();

        for (std::size_t level = min_level; level <= max_level; ++level)
        {
            update_ghost_periodic(level, field);
        }
    }

    template <class Field, class... Fields>
    void update_ghost_periodic(Field& field, Fields&... other_fields)
    {
        update_ghost_periodic(field);
        update_ghost_periodic(other_fields...);
    }

    // Merges the tags of each periodic ghost of `level` and of its image: both
    // get their union. The images held by a neighbour are exchanged in two
    // passes, ghosts from images then images from ghosts, from the plan of the
    // mesh.
    template <class Tag>
    void update_tag_periodic(std::size_t level, Tag& tag)
    {
        using tag_value_type     = typename Tag::value_type;
        constexpr std::size_t nc = Tag::n_comp;
        const auto& mesh         = tag.mesh();
        auto* data               = tag.data();

        // dest[k] |= src[k] for the n values from dest and src, which do not
        // overlap.
        auto merge_disjoint = [](tag_value_type* dest, const tag_value_type* src, std::size_t n)
        {
            for (std::size_t k = 0; k < n; ++k)
            {
                dest[k] |= src[k];
            }
        };
        // The same within the tag, as the field views do: from the values src
        // had before, even when a ghost row and its image overlap (a domain
        // narrower than the ghost width). Both pointers are in tag.data(), so
        // comparing them is well defined.
        std::vector<tag_value_type> overlap;
        auto merge_within = [&](tag_value_type* dest, const tag_value_type* src, std::size_t n)
        {
            if (dest < src + n && src < dest + n)
            {
                overlap.assign(src, src + n);
                src = overlap.data();
            }
            merge_disjoint(dest, src, n);
        };
        auto merge_images = [&](const auto& rows)
        {
            auto* ghosts = data + rows.at[0] * nc;
            auto* images = data + rows.at[1] * nc;
            merge_within(ghosts, images, rows.len * nc);
            merge_within(images, ghosts, rows.len * nc);
        };
        for (std::size_t d = 0; d < Tag::dim; ++d)
        {
            if (!mesh.is_periodic(d))
            {
                continue;
            }
            detail::for_each_table_entry(mesh, detail::periodic_copies{level, d}, merge_images);
#ifdef SAMURAI_WITH_MPI
            // ghosts from images, then images from ghosts
            detail::exchange_periodic_on_plan(tag, level, d, true, detail::PlanMessage::cell_tags, merge_disjoint);
            detail::exchange_periodic_on_plan(tag, level, d, false, detail::PlanMessage::cell_tags, merge_disjoint);
#endif
        }
    }
}
