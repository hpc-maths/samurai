// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "../algorithm.hpp"
#include "../array_of_interval_and_point.hpp"
#include "../stencil.hpp"
#include "../subset/node.hpp"
#include "../utils.hpp"
#include "neighbourhood_scope.hpp"

#ifdef SAMURAI_WITH_MPI
#include <boost/mpi/datatype.hpp>
#include <mpi.h>
#endif

// The plan of the ghost exchanges between subdomains: for each level and each neighbour, the cells
// of the interface and of the outer corners that a rank receives and sends, as runs of storage
// indices. A mesh records it once, when it is built (see Mesh_base::finalize_mesh), and every
// exchange of ghost values or of tags between subdomains reads it.
namespace samurai
{
    /// The cells an exchange between subdomains carries: those of the interface, or those of the
    /// interface and of the outer corners (the ghosts outside the domain that a neighbour fills, see
    /// outer_subdomain_corner).
    enum class ExchangedCells
    {
        interface,
        interface_and_corners
    };

    /// Consecutive cells in the storage of a field: [at, at + len).
    struct StorageRun
    {
        std::size_t at;
        std::size_t len;

        bool operator==(const StorageRun&) const = default;
    };

    /// The runs [first, last) of a plan, and their number of cells.
    struct RunRange
    {
        std::size_t first = 0;
        std::size_t last  = 0;
        std::size_t cells = 0;

        bool operator==(const RunRange&) const = default;
    };

    /// The plan of the exchanges between subdomains of a mesh.
    class NeighbourExchangePlan
    {
      public:

        /// What a rank exchanges with one neighbour at one level. The runs of the four ranges follow
        /// each other in this order, so that the cells received, with or without the outer corners,
        /// are one range, and so are the cells sent.
        struct Exchange
        {
            std::size_t neighbour = 0; ///< index in the neighbourhood
            int rank              = 0;
            RunRange received_interface;
            RunRange received_corners;
            RunRange sent_interface;
            RunRange sent_corners;

            RunRange received(ExchangedCells cells) const
            {
                return cells == ExchangedCells::interface ? received_interface : join(received_interface, received_corners);
            }

            RunRange sent(ExchangedCells cells) const
            {
                return cells == ExchangedCells::interface ? sent_interface : join(sent_interface, sent_corners);
            }

            bool operator==(const Exchange&) const = default;

          private:

            static RunRange join(const RunRange& a, const RunRange& b)
            {
                return {a.first, b.last, a.cells + b.cells};
            }
        };

        /// The exchanges of `level`, with the neighbours that have cells to send or to receive.
        std::span<const Exchange> at(std::size_t level) const
        {
            if (level >= m_levels.size())
            {
                return {};
            }
            return m_levels[level];
        }

        /// The runs of a range of this plan.
        std::span<const StorageRun> runs(const RunRange& range) const
        {
            return std::span<const StorageRun>(m_runs).subspan(range.first, range.last - range.first);
        }

        /// Whether the plan was recorded, for a mesh: it then has the levels of the mesh.
        bool recorded() const
        {
            return !m_levels.empty();
        }

        bool operator==(const NeighbourExchangePlan&) const = default;

        template <class Mesh, std::size_t dim>
        friend NeighbourExchangePlan make_exchange_plan(const Mesh& mesh, const NeighbourhoodScope<dim>& scope);

      private:

        std::vector<StorageRun> m_runs;
        std::vector<std::vector<Exchange>> m_levels;
    };

    /// The ghosts outside the domain that this rank fills for `neighbour` (to_send) or that `neighbour`
    /// fills for this rank (!to_send) at `level`: the ghost of a boundary layer belongs to the rank
    /// whose subdomain holds the inner cell facing it.
    template <bool to_send, class Mesh>
    auto outer_subdomain_corner(std::size_t level, const Mesh& mesh, const typename Mesh::mpi_subdomain_t& neighbour)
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

    /// The plan of the exchanges of `mesh` with the neighbours of `scope`, from the copies of the meshes
    /// of the neighbours that `mesh` holds. It depends on the cells of these copies within the margin
    /// of the scope only: a full copy and a copy cut to the margin give the same plan.
    ///
    /// The cells sent to a neighbour, in the interface then in the outer corners, are in the order of
    /// the cells that the neighbour receives from this rank in its own plan: both visit the same set
    /// expressions, from the two sides.
    template <class Mesh, std::size_t dim>
    NeighbourExchangePlan make_exchange_plan(const Mesh& mesh, const NeighbourhoodScope<dim>& scope)
    {
        using mesh_id_t = typename Mesh::mesh_id_t;

        NeighbourExchangePlan plan;
        auto& runs                = plan.m_runs;
        const auto& neighbourhood = mesh.mpi_neighbourhood();
        plan.m_levels.resize(mesh.max_level() + 1);

        const auto record = [&](auto&& set, std::size_t level)
        {
            RunRange range{runs.size(), runs.size(), 0};
            set(
                [&](const auto& i, const auto& index)
                {
                    runs.push_back({static_cast<std::size_t>(memory_offset(mesh, {level, i.start, index})), i.size()});
                    range.cells += i.size();
                });
            range.last = runs.size();
            return range;
        };
        const auto record_cells = [&](const auto& lca)
        {
            return record(
                [&](auto&& emit)
                {
                    for_each_interval(lca,
                                      [&](std::size_t, const auto& i, const auto& index)
                                      {
                                          emit(i, index);
                                      });
                },
                lca.level());
        };

        for (std::size_t level = 0; level <= mesh.max_level(); ++level)
        {
            const auto& mine = mesh[mesh_id_t::reference][level];
            for (std::size_t k = 0; k < neighbourhood.size(); ++k)
            {
                const auto& neighbour = neighbourhood[k];
                const auto& theirs    = neighbour.mesh[mesh_id_t::reference][level];
                if (mine.empty() || theirs.empty() || !scope.exchanges_with(neighbour.boxes, level))
                {
                    continue;
                }
                const std::size_t first = runs.size();
                NeighbourExchangePlan::Exchange exchange;
                exchange.neighbour          = k;
                exchange.rank               = neighbour.rank;
                exchange.received_interface = record(intersection(theirs, mine, neighbour.mesh.subdomain(level)), level);
                exchange.received_corners   = record_cells(outer_subdomain_corner<false>(level, mesh, neighbour));
                exchange.sent_interface     = record(intersection(mine, theirs, mesh.subdomain(level)), level);
                exchange.sent_corners       = record_cells(outer_subdomain_corner<true>(level, mesh, neighbour));
                if (exchange.received(ExchangedCells::interface_and_corners).cells == 0
                    && exchange.sent(ExchangedCells::interface_and_corners).cells == 0)
                {
                    runs.resize(first);
                    continue;
                }
                plan.m_levels[level].push_back(exchange);
            }
        }
        return plan;
    }

#ifdef SAMURAI_WITH_MPI
    namespace detail
    {
        /// The messages of the exchanges that follow a plan.
        enum class PlanMessage
        {
            agreement,
            field_values,
            cell_tags
        };

        inline constexpr std::size_t plan_max_levels = 64;

        /// The tag of the messages of an exchange that follows a plan: a range above every other
        /// convention of samurai (the rank of the receiver, the level of the graduation, ...), and below
        /// what MPI allows. The level keeps the messages of two successive levels apart.
        inline int plan_tag(std::size_t level, PlanMessage message)
        {
            static const int base = []
            {
                int* upper_bound = nullptr;
                int found        = 0;
                MPI_Comm_get_attr(MPI_COMM_WORLD, MPI_TAG_UB, &upper_bound, &found);
                const int highest = (found != 0 && upper_bound != nullptr) ? *upper_bound : 32767;
                return std::min(1 << 20, highest - 4 * static_cast<int>(plan_max_levels + 1));
            }();
            return base + 4 * static_cast<int>(level) + static_cast<int>(message);
        }

        /// How values of type T go through MPI: as their own MPI datatype when boost.mpi knows one,
        /// byte for byte otherwise.
        template <class T>
        struct MpiValues
        {
            static_assert(std::is_trivially_copyable_v<T>, "the values exchanged between subdomains must be trivially copyable");

            static constexpr bool native = boost::mpi::is_mpi_datatype<T>::value;

            static MPI_Datatype type()
            {
                if constexpr (native)
                {
                    return boost::mpi::get_mpi_datatype<T>(T{});
                }
                else
                {
                    return MPI_BYTE;
                }
            }

            static int count(std::size_t values)
            {
                const std::size_t count = native ? values : values * sizeof(T);
                if (count > static_cast<std::size_t>(std::numeric_limits<int>::max()))
                {
                    std::cerr << "samurai: a message between subdomains holds " << count << " MPI elements, more than MPI counts"
                              << std::endl;
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
                return static_cast<int>(count);
            }
        };

        /// The buffers of the exchanges of a ghost update, kept from one level to the next.
        template <class T>
        struct PlanBuffers
        {
            std::vector<T> received;
            std::vector<T> sent;
            std::vector<MPI_Request> requests;
        };

        /// One exchange of `level` from `plan`: one message to each neighbour with cells to send, one
        /// from each neighbour with cells to receive, sizes known on both sides. `values` is the number
        /// of values of a cell (of all the fields together). pack(runs, out) writes the values of the
        /// cells of `runs` from `out` on and returns the end; unpack(runs, in) reads them and returns
        /// the end.
        template <class T, class Pack, class Unpack>
        void exchange_on_plan(const NeighbourExchangePlan& plan,
                              std::size_t level,
                              ExchangedCells cells,
                              PlanMessage message,
                              std::size_t values,
                              PlanBuffers<T>& buffers,
                              Pack&& pack,
                              Unpack&& unpack)
        {
            const auto exchanges = plan.at(level);
            if (exchanges.empty())
            {
                return;
            }
            std::size_t received = 0;
            std::size_t sent     = 0;
            for (const auto& exchange : exchanges)
            {
                received += exchange.received(cells).cells;
                sent += exchange.sent(cells).cells;
            }
            buffers.received.resize(received * values);
            buffers.sent.resize(sent * values);
            buffers.requests.clear();

            using mpi_values        = MpiValues<T>;
            const MPI_Datatype type = mpi_values::type();
            const int tag           = plan_tag(level, message);

            T* receive_at = buffers.received.data();
            for (const auto& exchange : exchanges)
            {
                const std::size_t n = exchange.received(cells).cells * values;
                if (n != 0)
                {
                    buffers.requests.emplace_back();
                    MPI_Irecv(receive_at, mpi_values::count(n), type, exchange.rank, tag, MPI_COMM_WORLD, &buffers.requests.back());
                    receive_at += n;
                }
            }
            T* send_at = buffers.sent.data();
            for (const auto& exchange : exchanges)
            {
                const std::size_t n = exchange.sent(cells).cells * values;
                if (n != 0)
                {
                    T* first = send_at;
                    send_at  = pack(plan.runs(exchange.sent(cells)), send_at);
                    assert(send_at == first + n && "exchange_on_plan: pack wrote a wrong number of values");
                    buffers.requests.emplace_back();
                    MPI_Isend(first, mpi_values::count(n), type, exchange.rank, tag, MPI_COMM_WORLD, &buffers.requests.back());
                }
            }
            MPI_Waitall(static_cast<int>(buffers.requests.size()), buffers.requests.data(), MPI_STATUSES_IGNORE);

            const T* read_at = buffers.received.data();
            for (const auto& exchange : exchanges)
            {
                if (exchange.received(cells).cells != 0)
                {
                    read_at = unpack(plan.runs(exchange.received(cells)), read_at);
                }
            }
            assert(read_at == buffers.received.data() + buffers.received.size() && "exchange_on_plan: unpack read a wrong number of values");
        }

        /// Whether the plans of the ranks agree: each rank tells each neighbour it exchanges with at one
        /// level at least how many cells it will send it at each level, in the interface and in the outer
        /// corners, and compares with what it expects to receive. Collective over the neighbourhoods:
        /// every rank calls it after recording its plan. The ranks that talk are chosen by the scope, the
        /// same on both sides, never by the plan, which is what is checked.
        ///
        /// A disagreement means that a rank does not hold the cells of a neighbour that it needs (with
        /// the scope restricted, that the margin does not cover the mesh): the exchanges would send the
        /// wrong values or wait for messages that do not come. Returns its description, or an empty
        /// string when every count agrees.
        template <class Mesh, std::size_t dim>
        std::string check_exchange_plan(const NeighbourExchangePlan& plan, const Mesh& mesh, const NeighbourhoodScope<dim>& scope)
        {
            const auto& neighbourhood  = mesh.mpi_neighbourhood();
            const std::size_t n        = neighbourhood.size();
            const std::size_t n_levels = Mesh::ca_type::max_size + 1;
            const std::size_t m        = 2 * n_levels; // interface, outer corners
            if (n == 0)
            {
                return {};
            }
            std::vector<std::vector<unsigned long long>> sent(n, std::vector<unsigned long long>(m, 0));
            std::vector<std::vector<unsigned long long>> expected(n, std::vector<unsigned long long>(m, 0));
            std::vector<std::vector<unsigned long long>> received(n, std::vector<unsigned long long>(m, 0));
            for (std::size_t level = 0; level < n_levels; ++level)
            {
                for (const auto& exchange : plan.at(level))
                {
                    sent[exchange.neighbour][2 * level]         = exchange.sent_interface.cells;
                    sent[exchange.neighbour][2 * level + 1]     = exchange.sent_corners.cells;
                    expected[exchange.neighbour][2 * level]     = exchange.received_interface.cells;
                    expected[exchange.neighbour][2 * level + 1] = exchange.received_corners.cells;
                }
            }

            std::vector<bool> talks(n, false);
            std::vector<MPI_Request> requests;
            requests.reserve(2 * n);
            const int tag = plan_tag(0, PlanMessage::agreement);
            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t level = 0; level <= mesh.max_level() && !talks[k]; ++level)
                {
                    talks[k] = scope.exchanges_with(neighbourhood[k].boxes, level);
                }
                if (talks[k])
                {
                    requests.emplace_back();
                    MPI_Irecv(received[k].data(),
                              static_cast<int>(m),
                              MPI_UNSIGNED_LONG_LONG,
                              neighbourhood[k].rank,
                              tag,
                              MPI_COMM_WORLD,
                              &requests.back());
                }
            }
            for (std::size_t k = 0; k < n; ++k)
            {
                if (talks[k])
                {
                    requests.emplace_back();
                    MPI_Isend(sent[k].data(),
                              static_cast<int>(m),
                              MPI_UNSIGNED_LONG_LONG,
                              neighbourhood[k].rank,
                              tag,
                              MPI_COMM_WORLD,
                              &requests.back());
                }
            }
            MPI_Waitall(static_cast<int>(requests.size()), requests.data(), MPI_STATUSES_IGNORE);

            for (std::size_t k = 0; k < n; ++k)
            {
                for (std::size_t c = 0; c < m; ++c)
                {
                    // a neighbour this rank does not talk to sends nothing, and must be sent nothing
                    if (received[k][c] != expected[k][c] || (!talks[k] && sent[k][c] != 0))
                    {
                        std::ostringstream message;
                        message << "expects " << expected[k][c] << " cells in the " << (c % 2 == 0 ? "interface" : "outer corners")
                                << " at level " << c / 2 << " from rank " << neighbourhood[k].rank << ", which sends " << received[k][c]
                                << ": the ranks do not hold the same cells of each other";
                        if (scope.is_restricted())
                        {
                            message << " (the margin of the exchanges restricted to the neighbourhood, " << scope.margin()
                                    << " cells, does not cover this mesh)";
                        }
                        return message.str();
                    }
                }
            }
            return {};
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
}
