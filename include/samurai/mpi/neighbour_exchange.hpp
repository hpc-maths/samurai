// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#ifdef SAMURAI_WITH_MPI

#include <cstddef>
#include <stdexcept>
#include <vector>

#include <boost/mpi/communicator.hpp>
#include <boost/mpi/packed_iarchive.hpp>
#include <boost/mpi/packed_oarchive.hpp>
#include <mpi.h>

// The exchanges of serialised data with the neighbourhood: each rank sends each neighbour one message,
// built by a packed archive, and reads the one each neighbour sends it. The messages are written in, and
// received into, buffers that every exchange reuses, so that an exchange allocates no memory once the
// buffers are large enough. A packed archive grows its buffer with MPI_Alloc_mem, and memory obtained
// afresh at each message is costly to send on some networks.
namespace samurai
{
    /// The tag of the messages of an exchange: one fixed tag, or the rank of the receiver.
    class NeighbourMessageTag
    {
      public:

        static NeighbourMessageTag fixed(int tag)
        {
            return NeighbourMessageTag{tag};
        }

        static NeighbourMessageTag receiver_rank()
        {
            return NeighbourMessageTag{-1};
        }

        int for_receiver(int receiver) const
        {
            return m_tag < 0 ? receiver : m_tag;
        }

      private:

        explicit NeighbourMessageTag(int tag)
            : m_tag(tag)
        {
        }

        int m_tag;
    };

    namespace detail
    {
        using packed_buffer = boost::mpi::packed_oarchive::buffer_type;

        // The buffers of the exchanges. They only grow, and are shared by all the exchanges, which are
        // never nested. They are never destroyed: a packed buffer is released by MPI_Free_mem, which
        // must not be called after MPI_Finalize, and a mesh may outlive it.
        struct NeighbourBuffers
        {
            std::vector<packed_buffer> outgoing;
            packed_buffer incoming;
            std::vector<MPI_Request> requests;
            bool in_use = false;
        };

        inline NeighbourBuffers& neighbour_buffers()
        {
            static NeighbourBuffers& buffers = *new NeighbourBuffers();
            return buffers;
        }

        // Marks the buffers as in use for the lifetime of an exchange.
        class BuffersInUse
        {
          public:

            explicit BuffersInUse(NeighbourBuffers& buffers)
                : m_buffers(buffers)
            {
                if (m_buffers.in_use)
                {
                    throw std::logic_error("samurai::exchange_with_neighbours: an exchange was started inside another one");
                }
                m_buffers.in_use = true;
            }

            ~BuffersInUse()
            {
                m_buffers.in_use = false;
            }

            BuffersInUse(const BuffersInUse&)            = delete;
            BuffersInUse& operator=(const BuffersInUse&) = delete;

          private:

            NeighbourBuffers& m_buffers;
        };

        inline int neighbour_rank(int rank)
        {
            return rank;
        }

        template <class Neighbour>
        int neighbour_rank(const Neighbour& neighbour)
        {
            return neighbour.rank;
        }

        // Sends the buffer `outgoing[slot(k)]` to each neighbour k that takes part, then receives the
        // message of each of them, in the order of the neighbourhood, and gives it to read(ia, k).
        template <class Neighbourhood, class TakesPart, class Slot, class Read>
        void send_and_receive_messages(const boost::mpi::communicator& world,
                                       const Neighbourhood& neighbours,
                                       NeighbourMessageTag tag,
                                       TakesPart&& takes_part,
                                       Slot&& slot,
                                       Read&& read,
                                       NeighbourBuffers& buffers)
        {
            const MPI_Comm comm = world;

            buffers.requests.clear();
            for (std::size_t k = 0; k < neighbours.size(); ++k)
            {
                if (!takes_part(k))
                {
                    continue;
                }
                const int rank             = neighbour_rank(neighbours[k]);
                const packed_buffer& bytes = buffers.outgoing[slot(k)];
                buffers.requests.emplace_back();
                MPI_Isend(bytes.data(), static_cast<int>(bytes.size()), MPI_PACKED, rank, tag.for_receiver(rank), comm, &buffers.requests.back());
            }

            const int receive_tag = tag.for_receiver(world.rank());
            for (std::size_t k = 0; k < neighbours.size(); ++k)
            {
                if (!takes_part(k))
                {
                    continue;
                }
                const int rank = neighbour_rank(neighbours[k]);
                MPI_Status status;
                MPI_Probe(rank, receive_tag, comm, &status);
                int count = 0;
                MPI_Get_count(&status, MPI_PACKED, &count);
                buffers.incoming.resize(static_cast<std::size_t>(count)); // never shrinks the capacity
                MPI_Recv(buffers.incoming.data(), count, MPI_PACKED, rank, receive_tag, comm, MPI_STATUS_IGNORE);
                boost::mpi::packed_iarchive ia(world, buffers.incoming, boost::archive::no_header, 0);
                read(ia, k);
            }

            MPI_Waitall(static_cast<int>(buffers.requests.size()), buffers.requests.data(), MPI_STATUSES_IGNORE);
        }

        // Clears `buffer` and gives write a packed archive over it.
        template <class Write>
        void pack_message(const boost::mpi::communicator& world, packed_buffer& buffer, Write&& write)
        {
            buffer.clear(); // keeps the capacity
            boost::mpi::packed_oarchive oa(world, buffer);
            write(oa);
        }
    }

    /// Sends each neighbour k for which takes_part(k) holds what write(oa, k) serialises into the
    /// packed archive oa, and calls read(ia, k) with a packed archive over what neighbour k sent, for
    /// the same neighbours: one message each way per neighbour. The neighbourhood is a random-access
    /// range of ranks, or of anything with a `rank` member; both ranks of a pair must agree that they
    /// exchange. write is called for every neighbour before read is called for any, the messages are
    /// received in the order of the neighbourhood, and the exchange returns once every message is sent
    /// and received. write and read must not start an exchange themselves.
    ///
    /// Several payloads for one neighbour go into one message by writing them one after the other in
    /// write, and reading them back in the same order in read.
    template <class Neighbourhood, class TakesPart, class Write, class Read>
    void
    exchange_with_neighbours(const Neighbourhood& neighbours, NeighbourMessageTag tag, TakesPart&& takes_part, Write&& write, Read&& read)
    {
        if (neighbours.size() == 0)
        {
            return;
        }
        const boost::mpi::communicator world;
        auto& buffers = detail::neighbour_buffers();
        const detail::BuffersInUse in_use(buffers);
        if (buffers.outgoing.size() < neighbours.size())
        {
            buffers.outgoing.resize(neighbours.size());
        }
        for (std::size_t k = 0; k < neighbours.size(); ++k)
        {
            if (takes_part(k))
            {
                detail::pack_message(world,
                                     buffers.outgoing[k],
                                     [&](auto& oa)
                                     {
                                         write(oa, k);
                                     });
            }
        }
        detail::send_and_receive_messages(
            world,
            neighbours,
            tag,
            takes_part,
            [](std::size_t k)
            {
                return k;
            },
            read,
            buffers);
    }

    /// exchange_with_neighbours with every neighbour.
    template <class Neighbourhood, class Write, class Read>
    void exchange_with_neighbours(const Neighbourhood& neighbours, NeighbourMessageTag tag, Write&& write, Read&& read)
    {
        exchange_with_neighbours(
            neighbours,
            tag,
            [](std::size_t)
            {
                return true;
            },
            write,
            read);
    }

    /// exchange_with_neighbours with every neighbour, sending all of them the same message, which
    /// write(oa) serialises once.
    template <class Neighbourhood, class Write, class Read>
    void exchange_same_with_neighbours(const Neighbourhood& neighbours, NeighbourMessageTag tag, Write&& write, Read&& read)
    {
        if (neighbours.size() == 0)
        {
            return;
        }
        const boost::mpi::communicator world;
        auto& buffers = detail::neighbour_buffers();
        const detail::BuffersInUse in_use(buffers);
        if (buffers.outgoing.empty())
        {
            buffers.outgoing.resize(1);
        }
        detail::pack_message(world, buffers.outgoing.front(), write);
        detail::send_and_receive_messages(
            world,
            neighbours,
            tag,
            [](std::size_t)
            {
                return true;
            },
            [](std::size_t)
            {
                return std::size_t{0};
            },
            read,
            buffers);
    }
}

#endif // SAMURAI_WITH_MPI
