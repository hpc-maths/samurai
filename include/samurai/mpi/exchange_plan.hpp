// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <iostream>
#include <limits>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "../algorithm.hpp"
#include "../array_of_interval_and_point.hpp"
#include "../periodic_bands.hpp"
#include "../subset/node.hpp"
#include "../utils.hpp"
#include "neighbourhood_scope.hpp"
#include "outer_ghost_owner.hpp"

#ifdef SAMURAI_WITH_MPI
#include <boost/mpi/datatype.hpp>
#include <mpi.h>
#endif

// The plan of the ghost exchanges between subdomains: for each level and each neighbour, the cells
// of the interface, of the out-of-domain ghosts and of the periodic ghosts that a rank receives and
// sends, as runs of storage indices. A mesh records it once, when it is built (see
// Mesh_base::finalize_mesh), and every exchange of ghost values or of tags between subdomains reads
// it.
namespace samurai
{
    /// The cells an exchange between subdomains carries: those of the interface, or those of the
    /// interface and the out-of-domain ghosts.
    ///
    /// Interface cells lie inside the global domain and belong to a neighbouring rank, their cell
    /// owner. Out-of-domain ghosts lie outside the global domain and are filled by the boundary
    /// conditions, which one rank evaluates for all: their computing rank (see
    /// out_of_domain_ghosts_sent_to). Both may lie outside the local subdomain: "out of domain" always
    /// refers to the global domain, never to the subdomain.
    ///
    /// On a domain that is not a box, a scheme fills the out-of-domain ghosts again with the B.C. of
    /// the direction of its fluxes before computing them (FV_scheme::apply_directional_bc): the B.C.
    /// ghosts of an axis are those that the B.C. of the faces of that axis fill, sent by the rank of
    /// the boundary cell to the ranks that hold them (see directional_bc_ghosts_sent_to).
    enum class ExchangedCells
    {
        interface,
        interface_and_out_of_domain_ghosts,
        directional_bc_ghosts_0,
        directional_bc_ghosts_1,
        directional_bc_ghosts_2
    };

    /// The B.C. ghosts of the faces of `axis` (see ExchangedCells).
    /// @throws std::invalid_argument when `axis` is not 0, 1 or 2
    inline ExchangedCells directional_bc_ghosts(std::size_t axis)
    {
        switch (axis)
        {
            case 0:
                return ExchangedCells::directional_bc_ghosts_0;
            case 1:
                return ExchangedCells::directional_bc_ghosts_1;
            case 2:
                return ExchangedCells::directional_bc_ghosts_2;
            default:
                throw std::invalid_argument(fmt::format("directional_bc_ghosts: axis {} is not 0, 1 or 2", axis));
        }
    }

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

        /// What a rank exchanges with one neighbour at one level. The runs of the first four ranges
        /// follow each other in this order, so that the cells received, with or without the
        /// out-of-domain ghosts, are one range, and so are the cells sent.
        ///
        /// The periodic ranges, direction by direction (empty in a direction that is not periodic),
        /// are exchanged on their own, one direction after the other (see update_ghost_periodic): the
        /// periodic ghosts of this rank whose image is a cell of the neighbour, and the cells of this
        /// rank that are the image of a periodic ghost of the neighbour. A periodic ghost lies outside
        /// the domain along one direction, and its image is its translate by one period, inside.
        struct Exchange
        {
            std::size_t neighbour = 0; ///< index in the neighbourhood
            int rank              = 0;
            RunRange received_interface;
            RunRange received_out_of_domain_ghosts;
            RunRange sent_interface;
            RunRange sent_out_of_domain_ghosts;
            std::array<RunRange, 3> received_periodic_ghosts{};
            std::array<RunRange, 3> sent_periodic_images{};
            /// The B.C. ghosts of each axis, on a domain that is not a box (see ExchangedCells)
            std::array<RunRange, 3> received_directional_bc_ghosts{};
            std::array<RunRange, 3> sent_directional_bc_ghosts{};

            RunRange received(ExchangedCells cells) const
            {
                switch (cells)
                {
                    case ExchangedCells::interface:
                        return received_interface;
                    case ExchangedCells::interface_and_out_of_domain_ghosts:
                        return join(received_interface, received_out_of_domain_ghosts);
                    case ExchangedCells::directional_bc_ghosts_0:
                        return received_directional_bc_ghosts[0];
                    case ExchangedCells::directional_bc_ghosts_1:
                        return received_directional_bc_ghosts[1];
                    case ExchangedCells::directional_bc_ghosts_2:
                        return received_directional_bc_ghosts[2];
                }
                throw std::invalid_argument("NeighbourExchangePlan::Exchange::received: not a category of ExchangedCells");
            }

            RunRange sent(ExchangedCells cells) const
            {
                switch (cells)
                {
                    case ExchangedCells::interface:
                        return sent_interface;
                    case ExchangedCells::interface_and_out_of_domain_ghosts:
                        return join(sent_interface, sent_out_of_domain_ghosts);
                    case ExchangedCells::directional_bc_ghosts_0:
                        return sent_directional_bc_ghosts[0];
                    case ExchangedCells::directional_bc_ghosts_1:
                        return sent_directional_bc_ghosts[1];
                    case ExchangedCells::directional_bc_ghosts_2:
                        return sent_directional_bc_ghosts[2];
                }
                throw std::invalid_argument("NeighbourExchangePlan::Exchange::sent: not a category of ExchangedCells");
            }

            /// Whether a periodic ghost is received or sent in some direction.
            bool has_periodic_cells() const
            {
                for (std::size_t d = 0; d < 3; ++d)
                {
                    if (received_periodic_ghosts[d].cells != 0 || sent_periodic_images[d].cells != 0)
                    {
                        return true;
                    }
                }
                return false;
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

    namespace detail
    {
        /// The out-of-domain ghosts of `level` that this rank fills for `neighbour` (to_send) or that
        /// `neighbour` fills for this rank (!to_send): those both ranks hold and whose computing rank is
        /// the sender (see for_each_owned_outer_ghosts).
        template <bool to_send, class Mesh>
        auto exchanged_out_of_domain_ghosts(std::size_t level,
                                            const Mesh& mesh,
                                            const OuterGhostsDelegatedByDirection<Mesh>& delegated,
                                            const typename Mesh::mpi_subdomain_t& neighbour)
        {
            using mesh_id_t  = typename Mesh::mesh_id_t;
            using lca_t      = typename Mesh::lca_type;
            using interval_t = typename Mesh::interval_t;
            using coord_t    = typename lca_t::coord_type;

            const auto& sender = to_send ? mesh : neighbour.mesh;
            auto held          = intersection(mesh[mesh_id_t::reference][level], neighbour.mesh[mesh_id_t::reference][level]);

            ArrayOfIntervalAndPoint<interval_t, coord_t> interval_list;
            for_each_owned_outer_ghosts(mesh,
                                        level,
                                        delegated,
                                        sender.subdomain(level),
                                        held,
                                        [&](auto&& owned_ghosts)
                                        {
                                            owned_ghosts(
                                                [&](const auto& i, const auto& index)
                                                {
                                                    interval_list.push_back(i, index);
                                                });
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
    }

    /// The out-of-domain ghosts of `level` that this rank fills for `neighbour`: the ghosts outside the
    /// domain, of the faces and of the edges and corners, that both ranks hold and whose computing
    /// rank is this one, the rank whose subdomain holds the boundary cell that the boundary
    /// conditions fill them from. `delegated` is outer_layers_delegated(mesh, level), computed once for all
    /// the neighbours.
    template <class Mesh>
    auto out_of_domain_ghosts_sent_to(std::size_t level,
                                      const Mesh& mesh,
                                      const OuterGhostsDelegatedByDirection<Mesh>& delegated,
                                      const typename Mesh::mpi_subdomain_t& neighbour)
    {
        return detail::exchanged_out_of_domain_ghosts<true>(level, mesh, delegated, neighbour);
    }

    template <class Mesh>
    auto out_of_domain_ghosts_sent_to(std::size_t level, const Mesh& mesh, const typename Mesh::mpi_subdomain_t& neighbour)
    {
        return out_of_domain_ghosts_sent_to(level, mesh, outer_layers_delegated(mesh, level), neighbour);
    }

    /// The out-of-domain ghosts of `level` that `neighbour` fills for this rank: those whose computing
    /// rank is `neighbour` (see out_of_domain_ghosts_sent_to).
    template <class Mesh>
    auto out_of_domain_ghosts_received_from(std::size_t level,
                                            const Mesh& mesh,
                                            const OuterGhostsDelegatedByDirection<Mesh>& delegated,
                                            const typename Mesh::mpi_subdomain_t& neighbour)
    {
        return detail::exchanged_out_of_domain_ghosts<false>(level, mesh, delegated, neighbour);
    }

    template <class Mesh>
    auto out_of_domain_ghosts_received_from(std::size_t level, const Mesh& mesh, const typename Mesh::mpi_subdomain_t& neighbour)
    {
        return out_of_domain_ghosts_received_from(level, mesh, outer_layers_delegated(mesh, level), neighbour);
    }

    namespace detail
    {
        /// The B.C. ghosts of the faces of `axis` at `level` that this rank fills for `neighbour`
        /// (to_send) or that `neighbour` fills for this rank (!to_send): those both ranks hold, within
        /// the ghost width of a boundary cell of the sender in `axis` and of a face of another axis.
        /// Elsewhere the ghost update already gives them the value of the B.C. of `axis` on every rank;
        /// at a re-entrant corner it gives them the value of the last direction, which the B.C. of
        /// `axis` replaces before the fluxes of `axis`. Empty when the outer layers of the axes do not
        /// overlap, as on a box. The B.C. of the direction -axis runs after that of +axis (see
        /// apply_field_bc), so a ghost within reach of both faces belongs to the rank of the boundary
        /// cell in -axis.
        /// @throws std::invalid_argument when `axis` is not an axis of the mesh
        template <bool to_send, class Mesh>
        auto
        exchanged_directional_bc_ghosts(std::size_t level, std::size_t axis, const Mesh& mesh, const typename Mesh::mpi_subdomain_t& neighbour)
        {
            if (axis >= Mesh::dim)
            {
                throw std::invalid_argument(
                    fmt::format("exchanged_directional_bc_ghosts: axis {} of a mesh of dimension {}", axis, Mesh::dim));
            }
            using mesh_id_t  = typename Mesh::mesh_id_t;
            using lca_t      = typename Mesh::lca_type;
            using interval_t = typename Mesh::interval_t;
            using coord_t    = typename lca_t::coord_type;

            const auto& sender = to_send ? mesh : neighbour.mesh;
            auto held          = intersection(mesh[mesh_id_t::reference][level], neighbour.mesh[mesh_id_t::reference][level]);
            auto domain        = self(mesh.domain(level));
            const int width    = mesh.ghost_width();

            DirectionVector<Mesh::dim> plus;
            plus.fill(0);
            plus[axis]       = 1;
            const auto minus = DirectionVector<Mesh::dim>(-plus);

            // the ghosts beyond the faces of another axis and of another direction
            typename Mesh::lcl_type other_axes_lcl(level, mesh.origin_point(), mesh.scaling_factor());
            for_each_cartesian_direction<Mesh::dim>(
                [&](auto direction_index, const auto& direction)
                {
                    if (direction_index != axis && !mesh.is_periodic(direction_index))
                    {
                        for_each_interval(mesh.direction_overlap(level, direction),
                                          [&](std::size_t, const auto& i, const auto& index)
                                          {
                                              other_axes_lcl[index].add_interval(i);
                                          });
                    }
                });
            const lca_t other_axes(other_axes_lcl);
            if (other_axes.empty())
            {
                return lca_t(level);
            }

            ArrayOfIntervalAndPoint<interval_t, coord_t> interval_list;
            const auto add = [&](const DirectionVector<Mesh::dim>& direction, const lca_t& later)
            {
                auto boundary_cells = intersection(mesh.domain_face(level, direction), sender[mesh_id_t::cells][level]);
                for (int layer = 1; layer <= width; ++layer)
                {
                    intersection(held, other_axes, difference(translate(boundary_cells, layer * direction), domain, later))(
                        [&](const auto& i, const auto& index)
                        {
                            interval_list.push_back(i, index);
                        });
                }
            };
            add(plus, mesh.direction_overlap(level, minus));
            add(minus, lca_t(level));
            interval_list.sort_intervals();

            lca_t lca(level);
            for (std::size_t k = 0; k < interval_list.size(); ++k)
            {
                const auto& [i, index] = interval_list[k];
                lca.add_interval_back(i, index);
            }
            return lca;
        }
    }

    /// The B.C. ghosts of the faces of `axis` at `level` that this rank fills for `neighbour` when a
    /// scheme applies the B.C. of that axis again (see ExchangedCells).
    /// @throws std::invalid_argument when `axis` is not an axis of the mesh
    template <class Mesh>
    auto directional_bc_ghosts_sent_to(std::size_t level, std::size_t axis, const Mesh& mesh, const typename Mesh::mpi_subdomain_t& neighbour)
    {
        return detail::exchanged_directional_bc_ghosts<true>(level, axis, mesh, neighbour);
    }

    /// The B.C. ghosts of the faces of `axis` at `level` that `neighbour` fills for this rank (see
    /// directional_bc_ghosts_sent_to).
    /// @throws std::invalid_argument when `axis` is not an axis of the mesh
    template <class Mesh>
    auto
    directional_bc_ghosts_received_from(std::size_t level, std::size_t axis, const Mesh& mesh, const typename Mesh::mpi_subdomain_t& neighbour)
    {
        return detail::exchanged_directional_bc_ghosts<false>(level, axis, mesh, neighbour);
    }

    /// The plan of the exchanges of `mesh` with the neighbours of `scope`, from the copies of the meshes
    /// of the neighbours that `mesh` holds. It depends on the cells of these copies within the margin
    /// of the scope only: a full copy and a copy cut to the margin give the same plan.
    ///
    /// The cells sent to a neighbour, in the interface, in the out-of-domain ghosts and in the periodic
    /// images, are in the order of the cells that the neighbour receives from this rank in its own plan:
    /// both visit the same set expressions, from the two sides.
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
            const auto& mine     = mesh[mesh_id_t::reference][level];
            const auto delegated = outer_layers_delegated(mesh, level);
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
                exchange.received_out_of_domain_ghosts = record_cells(out_of_domain_ghosts_received_from(level, mesh, delegated, neighbour));
                exchange.sent_interface            = record(intersection(mine, theirs, mesh.subdomain(level)), level);
                exchange.sent_out_of_domain_ghosts = record_cells(out_of_domain_ghosts_sent_to(level, mesh, delegated, neighbour));
                for (std::size_t d = 0; d < Mesh::dim; ++d)
                {
                    if (!mesh.is_periodic(d))
                    {
                        continue;
                    }
                    const detail::PeriodicBands<Mesh> bands(mesh, level, d);
                    // the periodic ghosts of this rank whose image the neighbour holds, then the cells
                    // of this rank that are the image of a ghost of the neighbour: the neighbour visits
                    // the same pairs, in the same order, from the other side
                    exchange.received_periodic_ghosts[d] = record(
                        [&](auto&& emit)
                        {
                            bands.for_each_ghost_with_image_in(neighbour.mesh[mesh_id_t::reference],
                                                               [&](const auto& i, const auto& index, const auto&, const auto&)
                                                               {
                                                                   emit(i, index);
                                                               });
                        },
                        level);
                    exchange.sent_periodic_images[d] = record(
                        [&](auto&& emit)
                        {
                            bands.for_each_ghost_of(neighbour.mesh[mesh_id_t::reference],
                                                    [&](const auto&, const auto&, const auto& i_image, const auto& index_image)
                                                    {
                                                        emit(i_image, index_image);
                                                    });
                        },
                        level);
                }
                std::size_t directional_cells = 0;
                if (mesh.has_direction_overlaps())
                {
                    // an empty range stays {0, 0, 0}, as on a box
                    const auto record_if_any = [&](const auto& lca, RunRange& range)
                    {
                        if (!lca.empty())
                        {
                            range = record_cells(lca);
                            directional_cells += range.cells;
                        }
                    };
                    for (std::size_t axis = 0; axis < Mesh::dim; ++axis)
                    {
                        record_if_any(directional_bc_ghosts_received_from(level, axis, mesh, neighbour),
                                      exchange.received_directional_bc_ghosts[axis]);
                        record_if_any(directional_bc_ghosts_sent_to(level, axis, mesh, neighbour), exchange.sent_directional_bc_ghosts[axis]);
                    }
                }
                if (exchange.received(ExchangedCells::interface_and_out_of_domain_ghosts).cells == 0
                    && exchange.sent(ExchangedCells::interface_and_out_of_domain_ghosts).cells == 0 && !exchange.has_periodic_cells()
                    && directional_cells == 0)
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
        /// from each neighbour with cells to receive, sizes known on both sides. received(exchange) and
        /// sent(exchange) give the ranges of an exchange of the plan that are received and sent; the
        /// range a rank sends is the one its neighbour receives. `values` is the number of values of a
        /// cell (of all the fields together). pack(runs, out) writes the values of the cells of `runs`
        /// from `out` on and returns the end; unpack(runs, in) reads them and returns the end, one
        /// neighbour after the other in the order of the neighbourhood.
        template <class T, class Received, class Sent, class Pack, class Unpack>
        void exchange_ranges_on_plan(const NeighbourExchangePlan& plan,
                                     std::size_t level,
                                     Received&& received_of,
                                     Sent&& sent_of,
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
                received += received_of(exchange).cells;
                sent += sent_of(exchange).cells;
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
                const std::size_t n = received_of(exchange).cells * values;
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
                const std::size_t n = sent_of(exchange).cells * values;
                if (n != 0)
                {
                    T* first = send_at;
                    send_at  = pack(plan.runs(sent_of(exchange)), send_at);
                    assert(send_at == first + n && "exchange_on_plan: pack wrote a wrong number of values");
                    buffers.requests.emplace_back();
                    MPI_Isend(first, mpi_values::count(n), type, exchange.rank, tag, MPI_COMM_WORLD, &buffers.requests.back());
                }
            }
            MPI_Waitall(static_cast<int>(buffers.requests.size()), buffers.requests.data(), MPI_STATUSES_IGNORE);

            const T* read_at = buffers.received.data();
            for (const auto& exchange : exchanges)
            {
                if (received_of(exchange).cells != 0)
                {
                    read_at = unpack(plan.runs(received_of(exchange)), read_at);
                }
            }
            assert(read_at == buffers.received.data() + buffers.received.size() && "exchange_on_plan: unpack read a wrong number of values");
        }

        /// The exchange of the cells `cells` of `level` from `plan` (see exchange_ranges_on_plan).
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
            exchange_ranges_on_plan<T>(
                plan,
                level,
                [cells](const NeighbourExchangePlan::Exchange& exchange)
                {
                    return exchange.received(cells);
                },
                [cells](const NeighbourExchangePlan::Exchange& exchange)
                {
                    return exchange.sent(cells);
                },
                message,
                values,
                buffers,
                std::forward<Pack>(pack),
                std::forward<Unpack>(unpack));
        }

        /// Copies the values of the cells of `runs`, `n_comp` per cell, from the storage `data` of a field
        /// to `out`, and returns the end of what it wrote: the pack of exchange_ranges_on_plan.
        template <class T>
        T* pack_runs(std::span<const StorageRun> runs, const T* data, std::size_t n_comp, T* out)
        {
            for (const auto& run : runs)
            {
                out = std::copy(data + run.at * n_comp, data + (run.at + run.len) * n_comp, out);
            }
            return out;
        }

        /// Stores the values read from `in` into the cells of `runs` of the storage `data` of a field,
        /// `n_comp` per cell, with store(to, from, n) for the n values of each run, and returns the end
        /// of what it read: the unpack of exchange_ranges_on_plan.
        template <class T, class Store>
        const T* unpack_runs(std::span<const StorageRun> runs, T* data, std::size_t n_comp, const T* in, Store&& store)
        {
            for (const auto& run : runs)
            {
                store(data + run.at * n_comp, in, run.len * n_comp);
                in += run.len * n_comp;
            }
            return in;
        }

        /// unpack_runs that overwrites the values of the cells with those received.
        template <class T>
        const T* unpack_runs(std::span<const StorageRun> runs, T* data, std::size_t n_comp, const T* in)
        {
            return unpack_runs(runs,
                               data,
                               n_comp,
                               in,
                               [](T* to, const T* from, std::size_t n)
                               {
                                   std::copy(from, from + n, to);
                               });
        }

        /// The exchange of the values of the cells `cells` of `level` of several fields from the plan of
        /// the mesh of `field`, in one message per neighbour that holds the values of every field in the
        /// order [field, other_fields...]: the result is the one of an exchange of each field on its own.
        /// The fields hold the cells of field.mesh(), so the storage indices of its plan.
        template <class Field, class... Fields>
        void exchange_field_values_on_plan(PlanBuffers<typename Field::value_type>& buffers,
                                           std::size_t level,
                                           ExchangedCells cells,
                                           Field& field,
                                           Fields&... other_fields)
        {
            using value_t = typename Field::value_type;
            static_assert((std::is_same_v<value_t, typename Fields::value_type> && ...),
                          "aggregated ghost update requires all fields to share the same value_type");

            constexpr std::size_t values = (Field::n_comp + ... + Fields::n_comp);
            exchange_on_plan<value_t>(
                field.mesh().exchange_plan(),
                level,
                cells,
                PlanMessage::field_values,
                values,
                buffers,
                [&](std::span<const StorageRun> runs, value_t* out)
                {
                    out = pack_runs(runs, field.data(), Field::n_comp, out);
                    ((out = pack_runs(runs, other_fields.data(), Fields::n_comp, out)), ...);
                    return out;
                },
                [&](std::span<const StorageRun> runs, const value_t* in)
                {
                    in = unpack_runs(runs, field.data(), Field::n_comp, in);
                    ((in = unpack_runs(runs, other_fields.data(), Fields::n_comp, in)), ...);
                    return in;
                });
        }

        /// Whether the plans of the ranks agree: each rank tells each neighbour it exchanges with at one
        /// level at least how many cells it will send it at each level, in the interface, in the
        /// out-of-domain ghosts and in the periodic images of each direction, and compares with what it
        /// expects to receive. Collective over the neighbourhoods:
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
            // per level: interface, out-of-domain ghosts, periodic cells of each direction, B.C. ghosts of each axis
            constexpr std::size_t categories = 8;
            const std::size_t m              = categories * n_levels;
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
                    auto* to   = sent[exchange.neighbour].data() + categories * level;
                    auto* from = expected[exchange.neighbour].data() + categories * level;
                    to[0]      = exchange.sent_interface.cells;
                    to[1]      = exchange.sent_out_of_domain_ghosts.cells;
                    from[0]    = exchange.received_interface.cells;
                    from[1]    = exchange.received_out_of_domain_ghosts.cells;
                    for (std::size_t d = 0; d < 3; ++d)
                    {
                        to[2 + d]   = exchange.sent_periodic_images[d].cells;
                        from[2 + d] = exchange.received_periodic_ghosts[d].cells;
                        to[5 + d]   = exchange.sent_directional_bc_ghosts[d].cells;
                        from[5 + d] = exchange.received_directional_bc_ghosts[d].cells;
                    }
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
                        static constexpr std::array<const char*, categories> names{"interface",
                                                                                   "out-of-domain ghosts",
                                                                                   "periodic ghosts along x",
                                                                                   "periodic ghosts along y",
                                                                                   "periodic ghosts along z",
                                                                                   "B.C. ghosts of axis 0",
                                                                                   "B.C. ghosts of axis 1",
                                                                                   "B.C. ghosts of axis 2"};
                        message << "expects " << expected[k][c] << " cells in the " << names[c % categories] << " at level "
                                << c / categories << " from rank " << neighbourhood[k].rank << ", which sends " << received[k][c]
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

        /// Whether the ranks exchange the same cells, not only as many: each rank sends the coordinates
        /// of the cells of every range of its plan as it would send their values, and each receiver
        /// compares them, one by one in the order of the message, with the cells it stores the values
        /// in. check_exchange_plan compares the numbers of cells only: two different sets of out-of-domain
        /// ghosts of the same size pass it, and the values would then be written into the wrong ghosts.
        /// Checks the interface with the out-of-domain ghosts and the B.C. ghosts of each axis, not the
        /// periodic ranges, whose cells are translates of each other. Collective over the
        /// neighbourhoods, and as costly as a ghost update of a field of dim + 1 integers per cell:
        /// record_exchange_plan runs it in debug builds only. Returns the description of the first
        /// disagreement, or an empty string.
        template <class Mesh>
        std::string check_exchange_plan_cells(const Mesh& mesh)
        {
            using mesh_id_t             = typename Mesh::mesh_id_t;
            constexpr std::size_t dim   = Mesh::dim;
            using coordinates_t         = std::array<long long, dim + 1>; // level, then the indices of the cell
            const auto& plan            = mesh.exchange_plan();
            const auto& reference       = mesh[mesh_id_t::reference];
            const std::size_t n_storage = reference.nb_cells();

            std::vector<coordinates_t> stored(n_storage);
            for_each_cell(reference,
                          [&](const auto& cell)
                          {
                              auto& c = stored[cell.index];
                              c[0]    = static_cast<long long>(cell.level);
                              for (std::size_t d = 0; d < dim; ++d)
                              {
                                  c[d + 1] = static_cast<long long>(cell.indices[d]);
                              }
                          });

            std::ostringstream message;
            const auto describe = [&](const coordinates_t& c)
            {
                std::ostringstream os;
                os << "(level " << c[0];
                for (std::size_t d = 0; d < dim; ++d)
                {
                    os << ", " << c[d + 1];
                }
                os << ")";
                return os.str();
            };

            std::vector<ExchangedCells> categories{ExchangedCells::interface_and_out_of_domain_ghosts};
            for (std::size_t axis = 0; axis < dim; ++axis)
            {
                categories.push_back(directional_bc_ghosts(axis));
            }
            PlanBuffers<coordinates_t> buffers;
            for (const auto cells : categories)
            {
                for (std::size_t level = 0; level <= Mesh::ca_type::max_size; ++level)
                {
                    exchange_on_plan<coordinates_t>(
                        plan,
                        level,
                        cells,
                        PlanMessage::agreement,
                        1,
                        buffers,
                        [&](std::span<const StorageRun> runs, coordinates_t* out)
                        {
                            return pack_runs(runs, stored.data(), 1, out);
                        },
                        [&](std::span<const StorageRun> runs, const coordinates_t* in)
                        {
                            for (const auto& run : runs)
                            {
                                for (std::size_t k = 0; k < run.len; ++k, ++in)
                                {
                                    const auto& mine = stored[run.at + k];
                                    if (*in != mine && message.tellp() == 0)
                                    {
                                        message << "receives the cell " << describe(*in) << " where it expects " << describe(mine)
                                                << ": the ranks do not exchange the same cells";
                                    }
                                }
                            }
                            return in;
                        });
                }
            }
            return message.str();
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
