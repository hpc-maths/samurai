// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <type_traits>
#include <vector>

#include "../algorithm.hpp"
#include "../array_of_interval_and_point.hpp"
#include "../stencil.hpp"
#include "../tables/entry_table.hpp"
#include "../utils.hpp"

#ifdef SAMURAI_WITH_MPI
#include <boost/mpi.hpp>
namespace mpi = boost::mpi;
#endif

namespace samurai
{
    template <bool to_send, class Mesh>
    auto outer_subdomain_corner_of_mesh(std::size_t level, const Mesh& mesh, const typename Mesh::mpi_subdomain_t& neighbour)
    {
        using mesh_id_t  = typename Mesh::mesh_id_t;
        using lca_t      = typename Mesh::lca_type;
        using interval_t = typename Mesh::interval_t;
        using coord_t    = typename lca_t::coord_type;

        int ghost_width = mesh.ghost_width();

        ArrayOfIntervalAndPoint<interval_t, coord_t> interval_list;

        for_each_cartesian_direction<Mesh::dim>(
            [&](auto bdry_direction_index, const auto& bdry_direction)
            {
                if (!mesh.is_periodic(bdry_direction_index))
                {
                    auto domain = self(mesh.domain(level));
                    auto& mesh1 = to_send ? mesh : neighbour.mesh;
                    auto& mesh2 = to_send ? neighbour.mesh : mesh;

                    // The owner of an out-of-domain ghost is determined LAYER BY
                    // LAYER: the ghost at distance `layer` from the boundary
                    // belongs to the rank owning the inner cell facing it, i.e.
                    // whose subdomain translated by layer*direction covers it.
                    // A single translation of ghost_width for all layers would
                    // designate the rank owning the cell at distance ghost_width
                    // instead: wrong as soon as the partition splits the columns
                    // adjacent to the boundary (e.g. SFC partitions), and the
                    // wrong owner would then spread an unfilled value over the
                    // correctly filled one.
                    for (int layer = 1; layer <= ghost_width; ++layer)
                    {
                        // exact ghost layer `layer` in this direction
                        auto layer_band = difference(translate(domain, layer * bdry_direction),
                                                     translate(domain, (layer - 1) * bdry_direction));

                        auto owned_ghosts = intersection(mesh1[mesh_id_t::reference][level],
                                                         layer_band,
                                                         translate(self(mesh1.subdomain(level)), layer * bdry_direction));

                        auto neighbour_outer_corner = intersection(owned_ghosts, mesh2[mesh_id_t::reference][level]);
                        neighbour_outer_corner(
                            [&](const auto& i, const auto& index)
                            {
                                interval_list.push_back(i, index);
                            });
                    }
                }
            });

        // Ghosts outside the domain in several directions (edges, corners) lie
        // in no face band above. The corner extrapolation fills the ghost at
        // corner + offset from the inner corner cell, so its owner is the rank
        // whose subdomain holds that cell, as for the faces.
        for_each_diagonal_direction<Mesh::dim>(
            [&](const auto& direction)
            {
                for (std::size_t d = 0; d < Mesh::dim; ++d)
                {
                    if (direction[d] != 0 && mesh.is_periodic(d))
                    {
                        return;
                    }
                }
                auto corner = self(mesh.corner(direction)).on(level);
                auto& mesh1 = to_send ? mesh : neighbour.mesh;
                auto& mesh2 = to_send ? neighbour.mesh : mesh;

                // every offset with 1..ghost_width layers along each non-zero component
                auto offset = direction;
                std::vector<std::decay_t<decltype(direction)>> offsets{direction};
                for (std::size_t d = 0; d < Mesh::dim; ++d)
                {
                    if (direction[d] == 0)
                    {
                        continue;
                    }
                    const std::size_t n = offsets.size();
                    for (int layer = 2; layer <= ghost_width; ++layer)
                    {
                        for (std::size_t k = 0; k < n; ++k)
                        {
                            offset    = offsets[k];
                            offset[d] = layer * direction[d];
                            offsets.push_back(offset);
                        }
                    }
                }
                for (const auto& o : offsets)
                {
                    auto owned_ghosts = intersection(mesh1[mesh_id_t::reference][level],
                                                     translate(corner, o),
                                                     translate(self(mesh1.subdomain(level)), o),
                                                     mesh2[mesh_id_t::reference][level]);
                    owned_ghosts(
                        [&](const auto& i, const auto& index)
                        {
                            interval_list.push_back(i, index);
                        });
                }
            });

        interval_list.sort_intervals();

        lca_t lca(level);
        for (std::size_t k = 0; k < interval_list.size(); ++k)
        {
            const auto& [i, index] = interval_list[k];
            lca.add_interval_back(i, index);
        }

        return lca;
    }

    template <bool to_send, class Field>
    auto outer_subdomain_corner(std::size_t level, Field& field, const typename Field::mesh_t::mpi_subdomain_t& neighbour)
    {
        return outer_subdomain_corner_of_mesh<to_send>(level, field.mesh(), neighbour);
    }

#ifdef SAMURAI_WITH_MPI
    namespace detail
    {
        // One run of consecutive cells that a rank exchanges with a neighbour at a level, in the plan
        // of the exchanges of the level (see subdomain_exchange_plan).
        struct PlanRow
        {
            std::size_t len;       // cells
            std::size_t at;        // storage index of the first cell
            std::size_t neighbour; // index in the neighbourhood
            std::size_t kind;      // 0: received on the interface, 1: received in the outer corners,
                                   // 2: sent on the interface, 3: sent in the outer corners
        };

        inline constexpr std::size_t plan_received_interface = 0;
        inline constexpr std::size_t plan_received_corners   = 1;
        inline constexpr std::size_t plan_sent_interface     = 2;
        inline constexpr std::size_t plan_sent_corners       = 3;

        // What a rank exchanges at `level` with the neighbours that are near it, as rows of storage
        // indices: for each such neighbour, in the order of the neighbourhood, the rows received on the
        // interface, those received in the outer corners, those sent on the interface and those sent
        // in the outer corners. They are the rows that pack_subdomain_send and unpack_subdomain_recv
        // visit, in the same order. They depend on the meshes only, so they are kept with the mesh.
        //
        // Recording makes no MPI call: it is triggered at a point every rank reaches, by
        // record_exchange_plan, not when the table is first read.
        template <std::size_t dim>
        struct subdomain_exchange_plan
        {
            using entry_type = PlanRow;

            std::size_t level;

            template <class Mesh, class Emit>
            void produce(const Mesh& mesh, Emit& emit) const
            {
                using mesh_id_t           = typename Mesh::mesh_id_t;
                const auto& mine          = mesh[mesh_id_t::reference][level];
                const auto& neighbourhood = mesh.mpi_neighbourhood();
                for (std::size_t k = 0; k < neighbourhood.size(); ++k)
                {
                    const auto& neighbour = neighbourhood[k];
                    const auto& theirs    = neighbour.mesh[mesh_id_t::reference][level];
                    if (mine.empty() || theirs.empty() || !mesh.is_near(neighbour, level, mesh.neighbourhood_margin()))
                    {
                        continue;
                    }
                    const auto add = [&](std::size_t kind)
                    {
                        return [&, kind](const auto& i, const auto& index)
                        {
                            emit(PlanRow{i.size(), static_cast<std::size_t>(memory_offset(mesh, {level, i.start, index})), k, kind});
                        };
                    };
                    const auto add_corners = [&](const auto& corners, std::size_t kind)
                    {
                        for_each_interval(corners,
                                          [&](const auto, const auto& i, const auto& index)
                                          {
                                              add(kind)(i, index);
                                          });
                    };
                    intersection(theirs, mine, neighbour.mesh.subdomain(level))(add(plan_received_interface));
                    add_corners(outer_subdomain_corner_of_mesh<false>(level, mesh, neighbour), plan_received_corners);
                    intersection(mine, theirs, mesh.subdomain(level))(add(plan_sent_interface));
                    add_corners(outer_subdomain_corner_of_mesh<true>(level, mesh, neighbour), plan_sent_corners);
                }
            }
        };

        inline constexpr std::size_t plan_max_levels = 64;

        // The tags of the messages of the exchanges planned here: a range above every other convention of
        // samurai (the rank of the receiver, the level of the graduation, ...), and below what MPI allows.
        inline int plan_tag(std::size_t level, std::size_t what)
        {
            static const int base = []
            {
                int* upper_bound = nullptr;
                int found        = 0;
                MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &upper_bound, &found);
                const int highest = (found != 0 && upper_bound != nullptr) ? *upper_bound : 32767;
                return std::min(1 << 20, highest - 4 * static_cast<int>(plan_max_levels + 1));
            }();
            return base + 4 * static_cast<int>(level) + static_cast<int>(what);
        }

        inline constexpr std::size_t plan_tag_agreement = 0;
        inline constexpr std::size_t plan_tag_fields    = 1;
        inline constexpr std::size_t plan_tag_cell_tags = 2;

        // The plan of every level, recorded on the first call after the mesh was built, and the
        // agreement of the ranks on what it holds (see agree_on_exchange_plan). Collective: every rank
        // calls it at the same point, with the same levels recorded.
        template <class Mesh>
        void record_exchange_plan(const Mesh& mesh)
        {
            constexpr std::size_t dim = Mesh::dim;
            std::vector<std::size_t> recorded;
            for (std::size_t level = 0; level <= mesh.max_level(); ++level)
            {
                const subdomain_exchange_plan<dim> key{level};
                if (!mesh.entry_tables().contains(key))
                {
                    mesh.entry_tables().get(key, mesh);
                    recorded.push_back(level);
                }
            }
            if (recorded.empty())
            {
                return;
            }

            // Each rank tells each neighbour that is near it at one of the levels how many cells it will
            // send at each of them, in the interface and in the outer corners, and compares with what it
            // expects. A disagreement means that the margin is too small for this mesh: the neighbours
            // do not hold the same cells, and the next exchanges would send the wrong values or wait for
            // a message that does not come. No exception: the other rank would stay blocked.
            const auto& neighbourhood = mesh.mpi_neighbourhood();
            const std::size_t n       = neighbourhood.size();
            const std::size_t m       = 2 * recorded.size();
            if (n == 0)
            {
                return;
            }
            std::vector<std::vector<std::size_t>> sent(n, std::vector<std::size_t>(m, 0));
            std::vector<std::vector<std::size_t>> expected(n, std::vector<std::size_t>(m, 0));
            std::vector<std::vector<std::size_t>> received(n, std::vector<std::size_t>(m, 0));
            for (std::size_t j = 0; j < recorded.size(); ++j)
            {
                for (const auto& row : mesh.entry_tables().get(subdomain_exchange_plan<dim>{recorded[j]}, mesh).entries)
                {
                    auto& counts = row.kind >= plan_sent_interface ? sent[row.neighbour] : expected[row.neighbour];
                    counts[2 * j + row.kind % 2] += row.len;
                }
            }
            mpi::communicator world;
            std::vector<mpi::request> requests;
            std::vector<bool> talks(n, false);
            for (std::size_t k = 0; k < n; ++k)
            {
                talks[k] = std::any_of(recorded.begin(),
                                       recorded.end(),
                                       [&](std::size_t level)
                                       {
                                           return mesh.is_near(neighbourhood[k], level, mesh.neighbourhood_margin());
                                       });
                if (talks[k])
                {
                    requests.push_back(
                        world.irecv(neighbourhood[k].rank, plan_tag(0, plan_tag_agreement), received[k].data(), static_cast<int>(m)));
                }
            }
            for (std::size_t k = 0; k < n; ++k)
            {
                if (talks[k])
                {
                    requests.push_back(
                        world.isend(neighbourhood[k].rank, plan_tag(0, plan_tag_agreement), sent[k].data(), static_cast<int>(m)));
                }
            }
            mpi::wait_all(requests.begin(), requests.end());
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t c = 0; talks[k] && c < m; ++c)
                {
                    if (received[k][c] != expected[k][c])
                    {
                        std::cerr << "samurai: rank " << world.rank() << " expects " << expected[k][c] << " cells in the "
                                  << (c % 2 == 0 ? "interface" : "outer corners") << " at level " << recorded[c / 2] << " from rank "
                                  << neighbourhood[k].rank << ", which sends " << received[k][c]
                                  << ". The margin of the exchanges restricted to the neighbourhood (" << mesh.neighbourhood_margin()
                                  << " cells) does not cover this mesh: the neighbours do not hold the same cells." << std::endl;
                        world.abort(1);
                    }
                }
            }
        }

        // The rows of a level cut by neighbour: the rows received then the rows sent, with their number of cells.
        struct PlanSegment
        {
            std::size_t neighbour;
            std::size_t first_received, first_sent, end; // rows
            std::size_t received, sent;                  // cells
        };

        // `with_corners` false keeps the rows on the interface (the tags): those of kinds 0 and 2.
        inline void cut_plan(const std::vector<PlanRow>& rows, bool with_corners, std::vector<PlanSegment>& segments)
        {
            segments.clear();
            std::size_t r = 0;
            while (r < rows.size())
            {
                PlanSegment s{rows[r].neighbour, r, r, r, 0, 0};
                for (; r < rows.size() && rows[r].neighbour == s.neighbour; ++r)
                {
                    if (rows[r].kind == plan_received_interface || (with_corners && rows[r].kind == plan_received_corners))
                    {
                        s.received += rows[r].len;
                    }
                    else if (rows[r].kind == plan_sent_interface || (with_corners && rows[r].kind == plan_sent_corners))
                    {
                        s.sent += rows[r].len;
                    }
                    if (rows[r].kind < plan_sent_interface)
                    {
                        s.first_sent = r + 1;
                    }
                }
                s.end = r;
                if (s.received != 0 || s.sent != 0)
                {
                    segments.push_back(s);
                }
            }
        }

        // The buffers of the exchanges of a level, kept from one to the next.
        // The rows cut by neighbour are kept with them.
        template <class T>
        struct PlanBuffers
        {
            std::vector<T> received;
            std::vector<T> sent;
            std::vector<MPI_Request> requests;
            std::vector<PlanSegment> segments;
        };

        // One exchange of `level` from the plan, in one message per neighbour that has something to
        // send or to receive, sizes known on both sides. `values` is the number of values of a cell
        // (all the fields together); pack(first_row, last_row, out) writes the values of the sent rows
        // among [first_row, last_row) at `out`, unpack(first_row, last_row, in) reads those of the
        // received ones; both advance the pointer. Each skips the rows that are not of the kinds of
        // the exchange: the interface and the outer corners, or the interface alone (with_corners).
        template <class T, class Mesh, class Pack, class Unpack>
        void exchange_plan_rows(const Mesh& mesh,
                                std::size_t level,
                                bool with_corners,
                                std::size_t what,
                                std::size_t values,
                                MPI_Datatype type,
                                PlanBuffers<T>& buffers,
                                Pack&& pack,
                                Unpack&& unpack)
        {
            const auto& rows = mesh.entry_tables().get(subdomain_exchange_plan<Mesh::dim>{level}, mesh).entries;
            if (rows.empty())
            {
                return;
            }
            auto& segments = buffers.segments;
            cut_plan(rows, with_corners, segments);

            std::size_t received = 0;
            std::size_t sent     = 0;
            for (const auto& s : segments)
            {
                received += s.received;
                sent += s.sent;
            }
            buffers.received.resize(received * values);
            buffers.sent.resize(sent * values);
            buffers.requests.clear();

            const auto& neighbourhood = mesh.mpi_neighbourhood();
            mpi::communicator world;
            const MPI_Comm comm = world;
            const int tag       = plan_tag(level, what);

            T* received_at = buffers.received.data();
            for (const auto& s : segments)
            {
                if (s.received != 0)
                {
                    buffers.requests.emplace_back();
                    MPI_Irecv(received_at,
                              static_cast<int>(s.received * values),
                              type,
                              neighbourhood[s.neighbour].rank,
                              tag,
                              comm,
                              &buffers.requests.back());
                    received_at += s.received * values;
                }
            }
            T* sent_at = buffers.sent.data();
            for (const auto& s : segments)
            {
                if (s.sent == 0)
                {
                    continue;
                }
                T* first = sent_at;
                pack(rows.data() + s.first_sent, rows.data() + s.end, sent_at);
                buffers.requests.emplace_back();
                MPI_Isend(first, static_cast<int>(s.sent * values), type, neighbourhood[s.neighbour].rank, tag, comm, &buffers.requests.back());
            }
            MPI_Waitall(static_cast<int>(buffers.requests.size()), buffers.requests.data(), MPI_STATUSES_IGNORE);

            const T* read_at = buffers.received.data();
            for (const auto& s : segments)
            {
                if (s.received != 0)
                {
                    unpack(rows.data() + s.first_received, rows.data() + s.first_sent, read_at);
                }
            }
        }
    }

#else
    namespace detail
    {
        // Nothing to keep between exchanges without MPI.
        template <class T>
        struct PlanBuffers
        {
        };
    }
#endif // SAMURAI_WITH_MPI

    template <class Field>
    void update_tag_subdomains([[maybe_unused]] std::size_t level, [[maybe_unused]] Field& tag, [[maybe_unused]] bool erase = false)
    {
#ifdef SAMURAI_WITH_MPI
        using mesh_t    = typename Field::mesh_t;
        using value_t   = typename Field::value_type;
        using mesh_id_t = typename mesh_t::mesh_id_t;
        std::vector<mpi::request> req;

        auto& mesh = tag.mesh();
        if constexpr (std::is_same_v<value_t, std::uint8_t>)
        {
            if (mesh.restricts_exchanges() && entry_tables_enabled())
            {
                // The tags of the interface, from the plan of the level
                detail::record_exchange_plan(mesh);
                detail::PlanBuffers<std::uint8_t> buffers;
                auto* data = tag.data();
                detail::exchange_plan_rows<std::uint8_t>(
                    mesh,
                    level,
                    false,
                    detail::plan_tag_cell_tags,
                    1,
                    MPI_UINT8_T,
                    buffers,
                    [&](const detail::PlanRow* first, const detail::PlanRow* last, std::uint8_t*& out)
                    {
                        for (const auto* row = first; row != last; ++row)
                        {
                            if (row->kind == detail::plan_sent_interface)
                            {
                                out = std::copy(data + row->at, data + row->at + row->len, out);
                            }
                        }
                    },
                    [&](const detail::PlanRow* first, const detail::PlanRow* last, const std::uint8_t*& in)
                    {
                        for (const auto* row = first; row != last; ++row)
                        {
                            if (row->kind != detail::plan_received_interface)
                            {
                                continue;
                            }
                            for (std::size_t c = 0; c < row->len; ++c, ++in)
                            {
                                data[row->at + c] = erase ? *in : static_cast<std::uint8_t>(data[row->at + c] | *in);
                            }
                        }
                    });
                return;
            }
        }
        mpi::communicator world;
        std::vector<std::vector<value_t>> to_send(mesh.mpi_neighbourhood().size());

        // Both ranks of a pair decide the same: see exchange_subdomains_merged
        const bool restricted = mesh.restricts_exchanges();
        auto active           = [&](const auto& neighbour)
        {
            if (restricted)
            {
                return mesh.is_near(neighbour, level, mesh.neighbourhood_margin());
            }
            return !mesh[mesh_id_t::reference][level].empty() && !neighbour.mesh[mesh_id_t::reference][level].empty();
        };

        std::size_t i_neigh = 0;
        for (auto& neighbour : mesh.mpi_neighbourhood())
        {
            if (active(neighbour))
            {
                auto out_interface = intersection(mesh[mesh_id_t::reference][level],
                                                  neighbour.mesh[mesh_id_t::reference][level],
                                                  mesh.subdomain(level));
                out_interface(
                    [&](const auto& i, const auto& index)
                    {
                        std::copy(tag(level, i, index).begin(), tag(level, i, index).end(), std::back_inserter(to_send[i_neigh]));
                    });

                req.push_back(world.isend(neighbour.rank, neighbour.rank, to_send[i_neigh++]));
            }
        }

        for (auto& neighbour : mesh.mpi_neighbourhood())
        {
            if (active(neighbour))
            {
                std::vector<value_t> to_recv;
                std::ptrdiff_t count = 0;

                world.recv(neighbour.rank, world.rank(), to_recv);

                auto in_interface = intersection(mesh[mesh_id_t::reference][level],
                                                 neighbour.mesh[mesh_id_t::reference][level],
                                                 neighbour.mesh.subdomain(level));
                in_interface(
                    [&](const auto& i, const auto& index)
                    {
                        xt::xtensor<value_t, 1> neigh_tag = xt::empty_like(tag(level, i, index));
                        std::copy(to_recv.begin() + count, to_recv.begin() + count + static_cast<std::ptrdiff_t>(i.size()), neigh_tag.begin());
                        if (erase)
                        {
                            tag(level, i, index) = neigh_tag;
                        }
                        else
                        {
                            tag(level, i, index) |= neigh_tag;
                        }
                        count += static_cast<std::ptrdiff_t>(i.size());
                    });
            }
        }
        mpi::wait_all(req.begin(), req.end());

#endif
    }
}
