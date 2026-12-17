// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#ifdef SAMURAI_WITH_MPI

#include <atomic>
#include <cstddef>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <boost/mpi/communicator.hpp>
#include <boost/mpi/exception.hpp>
#include <boost/mpi/packed_iarchive.hpp>
#include <boost/mpi/packed_oarchive.hpp>
#include <mpi.h>

// The exchanges of serialised data with the neighbourhood: each rank sends each neighbour one message,
// built by a packed archive, and reads the one each neighbour sends it.
//
// Why the buffers are reused. A packed archive grows its buffer with MPI_Alloc_mem, and memory obtained
// afresh at each message is costly to send on some networks: on Adastra (cray-mpich, Slingshot), an
// 8-neighbour exchange of 200 B takes 19 us between nodes with reused buffers and about 150 us with fresh
// ones. The messages are therefore written in, and received into, buffers owned by a
// NeighbourExchangeContext, which every exchange through that context reuses: once they are large
// enough, an exchange allocates no memory.
//
// Why samurai uses one context that is never destroyed. The meshes are rebuilt at each adaptation, so
// buffers owned by a mesh would start empty each time. samurai exchanges through
// world_neighbour_exchange_context(), a context on MPI_COMM_WORLD built at its first use and never
// destroyed: a packed buffer is released by MPI_Free_mem, which must not be called after MPI_Finalize,
// and a mesh may outlive it.
//
// These tools are internal to samurai, hence in samurai::detail.
namespace samurai::detail
{
    /// The tag of the messages of an exchange: one fixed tag, or the rank of the receiver. Both ranks
    /// of a pair must use the same convention, and no other message with the same tag between the same
    /// ranks may be in flight during the exchange.
    class NeighbourMessageTag
    {
      public:

        /// Every message carries `tag`, which must be non-negative; the exchange also checks that it
        /// does not exceed MPI_TAG_UB of its communicator.
        static NeighbourMessageTag fixed(int tag)
        {
            if (tag < 0)
            {
                throw std::invalid_argument("samurai::detail::NeighbourMessageTag::fixed: the tag " + std::to_string(tag) + " is negative");
            }
            return NeighbourMessageTag{tag};
        }

        /// Every message carries the rank of its receiver in the communicator of the exchange.
        static NeighbourMessageTag receiver_rank()
        {
            return NeighbourMessageTag{receiver_rank_mode};
        }

        /// The tag of a message sent to `receiver`.
        int for_receiver(int receiver) const
        {
            return m_tag == receiver_rank_mode ? receiver : m_tag;
        }

      private:

        static constexpr int receiver_rank_mode = -1;

        explicit NeighbourMessageTag(int tag)
            : m_tag(tag)
        {
        }

        int m_tag;
    };

    using packed_buffer = boost::mpi::packed_oarchive::buffer_type;

    /// The communicator of a family of exchanges and the workspace they reuse: one outgoing buffer per
    /// neighbour slot, one incoming buffer, the requests and the neighbours that take part.
    ///
    /// - Ranks: the neighbourhoods given to an exchange hold ranks in this communicator.
    /// - Memory: the buffers only grow. A context keeps, until it is destroyed, the largest message it
    ///   has sent to each neighbour slot and the largest one it has received.
    /// - Lifetime: a context must be built after MPI_Init and destroyed before MPI_Finalize, because
    ///   its buffers are released by MPI_Free_mem (see world_neighbour_exchange_context()). A broken
    ///   context may be destroyed at any time: MPI may still use its buffers and requests, so they are
    ///   handed over to a process-lifetime storage and never released. That hand-over allocates
    ///   nothing (its storage is allocated with the context) and takes no lock.
    /// - Threads: one exchange at a time per context, from one thread. An exchange started while
    ///   another one runs on the same context, from a callback for instance, is refused. Distinct
    ///   contexts may be destroyed concurrently.
    /// - Errors: communication starts with the first send of an exchange. Any exception thrown before
    ///   it, MPI errors included (from the packed archive given to write, for instance), leaves the
    ///   context usable. Any MPI error or other exception thrown after it leaves the messages and
    ///   requests in an unknown state, so the context is broken: it refuses any further exchange,
    ///   with an empty neighbourhood too. The one exception is an exception from read that is not an
    ///   MPI error: the exchange completes before throwing it, and the context stays usable.
    class NeighbourExchangeContext
    {
      public:

        explicit NeighbourExchangeContext(const boost::mpi::communicator& comm)
            : m_comm(comm)
            , m_abandoned(std::make_unique<AbandonedWorkspace>())
        {
            int* tag_ub = nullptr;
            int found   = 0;
            check(MPI_Comm_get_attr(m_comm, MPI_TAG_UB, static_cast<void*>(&tag_ub), &found), "MPI_Comm_get_attr");
            m_tag_upper_bound = found != 0 ? *tag_ub : 32767; // the least value the standard allows
        }

        // A broken context hands its communicator, buffers and requests over to the process-lifetime
        // storage, since MPI may still use them. Swapping the vectors and the buffer keeps their
        // storage in place, where MPI may still read or write, and neither allocates nor throws.
        ~NeighbourExchangeContext()
        {
            if (m_state == State::broken)
            {
                m_abandoned->comm = m_comm;
                m_abandoned->outgoing.swap(m_outgoing);
                m_abandoned->incoming.swap(m_incoming);
                m_abandoned->requests.swap(m_requests);
                abandon(m_abandoned.release());
            }
        }

        NeighbourExchangeContext(const NeighbourExchangeContext&)            = delete;
        NeighbourExchangeContext& operator=(const NeighbourExchangeContext&) = delete;

        const boost::mpi::communicator& communicator() const
        {
            return m_comm;
        }

      private:

        // What a broken context leaves behind: a link of the process-lifetime storage.
        struct AbandonedWorkspace
        {
            boost::mpi::communicator comm;
            std::vector<packed_buffer> outgoing;
            packed_buffer incoming;
            std::vector<MPI_Request> requests;
            AbandonedWorkspace* next = nullptr;
        };

        static_assert(noexcept(std::declval<packed_buffer&>().swap(std::declval<packed_buffer&>())));
        static_assert(noexcept(std::declval<std::vector<packed_buffer>&>().swap(std::declval<std::vector<packed_buffer>&>())));

        // Links `workspace` to the process-lifetime storage, a list that is never released, not even
        // after MPI_Finalize. Lock-free, so that distinct contexts may be destroyed concurrently.
        static void abandon(AbandonedWorkspace* workspace) noexcept
        {
            static std::atomic<AbandonedWorkspace*> abandoned{nullptr};
            workspace->next = abandoned.load(std::memory_order_relaxed);
            while (!abandoned.compare_exchange_weak(workspace->next, workspace, std::memory_order_release, std::memory_order_relaxed))
            {
            }
        }

        // idle -> exchanging (an exchange has started, no message is in flight)
        //      -> communicating (from the first successful send until every message is sent and
        //         received)
        //      -> exchanging -> idle. An exchange that ends while communicating, or an MPI error,
        //      leaves the context broken.
        enum class State
        {
            idle,
            exchanging,
            communicating,
            broken
        };

        // Throws boost::mpi::exception if `code` is an MPI error, and marks the context as broken.
        void check(int code, const char* routine)
        {
            if (code != MPI_SUCCESS)
            {
                m_state = State::broken;
                throw boost::mpi::exception(routine, code);
            }
        }

        // The tag of a message to or from `rank`, checked against MPI_TAG_UB.
        int message_tag(NeighbourMessageTag tag, int rank) const
        {
            const int value = tag.for_receiver(rank);
            if (value > m_tag_upper_bound)
            {
                throw std::invalid_argument("samurai::detail::exchange_with_neighbours: the tag " + std::to_string(value)
                                            + " exceeds MPI_TAG_UB (" + std::to_string(m_tag_upper_bound) + ")");
            }
            return value;
        }

        // Marks the context as in use for the lifetime of an exchange.
        class Exchanging
        {
          public:

            explicit Exchanging(NeighbourExchangeContext& context)
                : m_context(context)
            {
                if (m_context.m_state == State::broken)
                {
                    throw std::logic_error("samurai::detail::exchange_with_neighbours: an MPI error interrupted an earlier exchange "
                                           "on this context, whose messages and requests are in an unknown state");
                }
                if (m_context.m_state != State::idle)
                {
                    throw std::logic_error("samurai::detail::exchange_with_neighbours: an exchange was started inside another one "
                                           "on the same context");
                }
                m_context.m_state = State::exchanging;
            }

            ~Exchanging()
            {
                if (m_context.m_state == State::exchanging)
                {
                    m_context.m_state = State::idle;
                }
                else if (m_context.m_state == State::communicating)
                {
                    m_context.m_state = State::broken; // left with messages in flight
                }
            }

            Exchanging(const Exchanging&)            = delete;
            Exchanging& operator=(const Exchanging&) = delete;

          private:

            NeighbourExchangeContext& m_context;
        };

        // Clears `buffer` and gives write a packed archive over it.
        template <class Write>
        void pack_message(packed_buffer& buffer, Write&& write) const
        {
            buffer.clear(); // keeps the capacity
            boost::mpi::packed_oarchive oa(m_comm, buffer);
            write(oa);
        }

        // Sends the buffer `m_outgoing[slot(k)]` to each neighbour k of m_participants, then receives
        // the message of each of them, in the order of the neighbourhood, and gives it to read(ia, k).
        //
        // If read throws, the remaining messages are still received, without being read, and the
        // sends completed, before the first exception is thrown again: the context is then ready for
        // another exchange. An MPI error, from MPI or from a packed archive in read, is thrown at
        // once and leaves the context broken, as does any other exception thrown while messages are
        // in flight.
        template <class Neighbourhood, class Slot, class Read>
        void send_and_receive_messages(const Neighbourhood& neighbours, NeighbourMessageTag tag, Slot&& slot, Read&& read);

        template <class Neighbourhood, class TakesPart, class Write, class Read>
        friend void exchange_with_neighbours(NeighbourExchangeContext& context,
                                             const Neighbourhood& neighbours,
                                             NeighbourMessageTag tag,
                                             TakesPart&& takes_part,
                                             Write&& write,
                                             Read&& read);

        template <class Neighbourhood, class Write, class Read>
        friend void exchange_same_with_neighbours(NeighbourExchangeContext& context,
                                                  const Neighbourhood& neighbours,
                                                  NeighbourMessageTag tag,
                                                  Write&& write,
                                                  Read&& read);

        boost::mpi::communicator m_comm;
        int m_tag_upper_bound = 0;
        std::vector<packed_buffer> m_outgoing;
        packed_buffer m_incoming;
        std::vector<std::size_t> m_participants;
        std::vector<MPI_Request> m_requests;
        std::vector<MPI_Status> m_statuses;
        std::unique_ptr<AbandonedWorkspace> m_abandoned; // where the workspace goes if the context is broken
        State m_state = State::idle;
    };

    /// The context of the exchanges of samurai, on MPI_COMM_WORLD. It is never destroyed, so that its
    /// buffers survive the meshes, which are rebuilt at each adaptation, and are never released after
    /// MPI_Finalize.
    inline NeighbourExchangeContext& world_neighbour_exchange_context()
    {
        static NeighbourExchangeContext& context = *new NeighbourExchangeContext(boost::mpi::communicator{});
        return context;
    }

    inline int neighbour_rank(int rank)
    {
        return rank;
    }

    template <class Neighbour>
    int neighbour_rank(const Neighbour& neighbour)
    {
        return neighbour.rank;
    }

    template <class Neighbourhood, class Slot, class Read>
    void
    NeighbourExchangeContext::send_and_receive_messages(const Neighbourhood& neighbours, NeighbourMessageTag tag, Slot&& slot, Read&& read)
    {
        const MPI_Comm comm = m_comm;

        // every tag is checked before the first message is sent
        const int receive_tag = message_tag(tag, m_comm.rank());
        for (const std::size_t k : m_participants)
        {
            message_tag(tag, neighbour_rank(neighbours[k]));
        }

        // allocated before the first send, so that no allocation but that of m_incoming can fail
        // while messages are in flight
        m_requests.clear();
        m_requests.reserve(m_participants.size());
        m_statuses.resize(m_participants.size());

        for (const std::size_t k : m_participants)
        {
            const int rank             = neighbour_rank(neighbours[k]);
            const packed_buffer& bytes = m_outgoing[slot(k)];
            m_requests.push_back(MPI_REQUEST_NULL);
            check(MPI_Isend(bytes.data(), static_cast<int>(bytes.size()), MPI_PACKED, rank, tag.for_receiver(rank), comm, &m_requests.back()),
                  "MPI_Isend");
            m_state = State::communicating; // from the first message in flight
        }

        std::exception_ptr read_error;
        for (const std::size_t k : m_participants)
        {
            const int rank = neighbour_rank(neighbours[k]);
            MPI_Status status;
            check(MPI_Probe(rank, receive_tag, comm, &status), "MPI_Probe");
            int count = 0;
            check(MPI_Get_count(&status, MPI_PACKED, &count), "MPI_Get_count");
            m_incoming.resize(static_cast<std::size_t>(count)); // never shrinks the capacity
            check(MPI_Recv(m_incoming.data(), count, MPI_PACKED, rank, receive_tag, comm, MPI_STATUS_IGNORE), "MPI_Recv");
            if (read_error)
            {
                continue; // received only to leave no message behind
            }
            try
            {
                boost::mpi::packed_iarchive ia(m_comm, m_incoming, boost::archive::no_header, 0);
                read(ia, k);
            }
            catch (const boost::mpi::exception&)
            {
                m_state = State::broken; // an MPI_Unpack error: thrown at once, without draining
                throw;
            }
            catch (...)
            {
                read_error = std::current_exception();
            }
        }

        const int code = MPI_Waitall(static_cast<int>(m_requests.size()), m_requests.data(), m_statuses.data());
        if (code == MPI_ERR_IN_STATUS)
        {
            for (const auto& status : m_statuses)
            {
                if (status.MPI_ERROR != MPI_SUCCESS && status.MPI_ERROR != MPI_ERR_PENDING)
                {
                    check(status.MPI_ERROR, "MPI_Waitall");
                }
            }
        }
        check(code, "MPI_Waitall");
        m_state = State::exchanging; // every message is sent and received

        if (read_error)
        {
            std::rethrow_exception(read_error);
        }
    }

    /// Sends each neighbour k for which takes_part(k) holds what write(oa, k) serialises into the
    /// packed archive oa, and calls read(ia, k) with a packed archive over what neighbour k sent, for
    /// the same neighbours: one message each way per neighbour, tagged by `tag`.
    ///
    /// The neighbourhood is a random-access range of ranks in the communicator of `context`, or of
    /// anything with a `rank` member; both ranks of a pair must agree that they exchange.
    ///
    /// takes_part is called once per neighbour, before anything else; then write is called for each
    /// neighbour that takes part, before any message is sent; then the messages are received, in the
    /// order of the neighbourhood, and read is called for each. The exchange returns once every message
    /// is sent and received. The callbacks must not start an exchange on the same context.
    ///
    /// Several payloads for one neighbour go into one message by writing them one after the other in
    /// write, and reading them back in the same order in read.
    ///
    /// Exceptions (see NeighbourExchangeContext): an exception thrown before the first send, from
    /// takes_part or write for instance, MPI errors included, leaves the context usable, but the
    /// neighbours wait for messages that will not come, so it must be thrown alike on every rank of
    /// the neighbourhood. An exception from read that is not an MPI error is thrown once every other
    /// message is received and every send completed, and leaves the context usable. Any other
    /// exception thrown after the first send, MPI errors (boost::mpi::exception) included, also those
    /// from the packed archive given to read, leaves the context broken.
    template <class Neighbourhood, class TakesPart, class Write, class Read>
    void exchange_with_neighbours(NeighbourExchangeContext& context,
                                  const Neighbourhood& neighbours,
                                  NeighbourMessageTag tag,
                                  TakesPart&& takes_part,
                                  Write&& write,
                                  Read&& read)
    {
        const NeighbourExchangeContext::Exchanging exchanging(context);
        if (neighbours.size() == 0)
        {
            return;
        }
        context.m_participants.clear();
        for (std::size_t k = 0; k < neighbours.size(); ++k)
        {
            if (takes_part(k))
            {
                context.m_participants.push_back(k);
            }
        }
        if (context.m_outgoing.size() < neighbours.size())
        {
            context.m_outgoing.resize(neighbours.size());
        }
        for (const std::size_t k : context.m_participants)
        {
            context.pack_message(context.m_outgoing[k],
                                 [&](auto& oa)
                                 {
                                     write(oa, k);
                                 });
        }
        context.send_and_receive_messages(
            neighbours,
            tag,
            [](std::size_t k)
            {
                return k;
            },
            read);
    }

    /// exchange_with_neighbours with every neighbour.
    template <class Neighbourhood, class Write, class Read>
    void exchange_with_neighbours(NeighbourExchangeContext& context,
                                  const Neighbourhood& neighbours,
                                  NeighbourMessageTag tag,
                                  Write&& write,
                                  Read&& read)
    {
        exchange_with_neighbours(
            context,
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
    void exchange_same_with_neighbours(NeighbourExchangeContext& context,
                                       const Neighbourhood& neighbours,
                                       NeighbourMessageTag tag,
                                       Write&& write,
                                       Read&& read)
    {
        const NeighbourExchangeContext::Exchanging exchanging(context);
        if (neighbours.size() == 0)
        {
            return;
        }
        context.m_participants.resize(neighbours.size());
        for (std::size_t k = 0; k < neighbours.size(); ++k)
        {
            context.m_participants[k] = k;
        }
        if (context.m_outgoing.empty())
        {
            context.m_outgoing.resize(1);
        }
        context.pack_message(context.m_outgoing.front(), write);
        context.send_and_receive_messages(
            neighbours,
            tag,
            [](std::size_t)
            {
                return std::size_t{0};
            },
            read);
    }
}

#endif // SAMURAI_WITH_MPI
