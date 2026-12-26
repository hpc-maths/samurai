// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

// The exchanges of serialised data with the neighbourhood through reused buffers
// (samurai/mpi/neighbour_exchange.hpp).

#include <cstddef>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#include <boost/mpi.hpp>
#include <boost/serialization/string.hpp>
#include <boost/serialization/vector.hpp>
#include <gtest/gtest.h>

#include <samurai/mpi/neighbour_exchange.hpp>

#include "mpi_test_utils.hpp"

namespace samurai
{
    namespace
    {
        using detail::NeighbourMessageTag;

        class neighbour_exchange : public samurai_test::MpiTest
        {
        };

        struct Neighbour
        {
            int rank;
        };

        // The previous and the next rank of `comm` on a ring, once each: a single neighbour with 2
        // ranks, none with 1.
        std::vector<Neighbour> ring_neighbours(const boost::mpi::communicator& comm = boost::mpi::communicator{})
        {
            const int size = comm.size();
            const int rank = comm.rank();
            std::vector<Neighbour> neighbours;
            if (size > 1)
            {
                neighbours.push_back({(rank + size - 1) % size});
            }
            if (size > 2)
            {
                neighbours.push_back({(rank + 1) % size});
            }
            return neighbours;
        }

        // A duplicate of MPI_COMM_WORLD that returns its errors instead of aborting.
        boost::mpi::communicator returning_errors()
        {
            const boost::mpi::communicator comm(boost::mpi::communicator{}, boost::mpi::comm_duplicate);
            MPI_Comm_set_errhandler(comm, MPI_ERRORS_RETURN);
            return comm;
        }

        // Expects `context` to be broken: it refuses any exchange, with an empty neighbourhood too.
        void expect_broken(detail::NeighbourExchangeContext& context)
        {
            auto write = [](auto& oa, std::size_t)
            {
                oa << 1;
            };
            auto read = [](auto& ia, std::size_t)
            {
                int value = 0;
                ia >> value;
            };
            const std::vector<int> self{context.communicator().rank()};
            EXPECT_THROW(detail::exchange_with_neighbours(context, self, NeighbourMessageTag::fixed(1), write, read), std::logic_error);
            EXPECT_THROW(detail::exchange_with_neighbours(context, std::vector<int>{}, NeighbourMessageTag::fixed(1), write, read),
                         std::logic_error);
            EXPECT_THROW(detail::exchange_same_with_neighbours(
                             context,
                             std::vector<int>{},
                             NeighbourMessageTag::fixed(1),
                             [](auto& oa)
                             {
                                 oa << 1;
                             },
                             read),
                         std::logic_error);
        }

        // A neighbourhood whose element access throws once it has been accessed `limit` times, to
        // inject a failure at a chosen point of an exchange.
        struct FailingNeighbourhood
        {
            std::vector<Neighbour> neighbours;
            std::size_t limit;
            mutable std::size_t accesses = 0;

            std::size_t size() const
            {
                return neighbours.size();
            }

            const Neighbour& operator[](std::size_t k) const
            {
                if (++accesses > limit)
                {
                    throw std::runtime_error("injected failure");
                }
                return neighbours[k];
            }
        };

        // A payload that tells who sent it to whom, of a size that depends on the round.
        std::vector<int> payload(int from, int to, std::size_t round)
        {
            std::vector<int> values(1 + (round * 997) % 5000, from * 1000 + to);
            values.front() = static_cast<int>(round);
            return values;
        }
    }

    // Rounds of growing and shrinking payloads, each sent to one neighbour, with a fixed tag and with
    // the receiver rank as tag: every neighbour receives exactly what was written for it, round after
    // round, through the same buffers.
    TEST_F(neighbour_exchange, each_neighbour_gets_its_own_payload)
    {
        const boost::mpi::communicator world;
        const auto neighbours = ring_neighbours();
        for (std::size_t round = 0; round < 12; ++round)
        {
            const auto tag = round % 2 == 0 ? NeighbourMessageTag::fixed(7) : NeighbourMessageTag::receiver_rank();
            std::vector<std::vector<int>> received(neighbours.size());
            detail::exchange_with_neighbours(
                detail::world_neighbour_exchange_context(),
                neighbours,
                tag,
                [&](auto& oa, std::size_t k)
                {
                    oa << payload(world.rank(), neighbours[k].rank, round);
                },
                [&](auto& ia, std::size_t k)
                {
                    ia >> received[k];
                });
            for (std::size_t k = 0; k < neighbours.size(); ++k)
            {
                EXPECT_EQ(received[k], payload(neighbours[k].rank, world.rank(), round)) << "round " << round << ", neighbour " << k;
            }
        }
    }

    // Several payloads written one after the other for one neighbour travel in one message and are
    // read back in the same order.
    TEST_F(neighbour_exchange, payloads_follow_each_other_in_one_message)
    {
        const boost::mpi::communicator world;
        const auto neighbours = ring_neighbours();
        std::vector<std::string> names(neighbours.size());
        std::vector<std::vector<int>> values(neighbours.size());
        std::vector<double> scalars(neighbours.size(), 0.);
        detail::exchange_with_neighbours(
            detail::world_neighbour_exchange_context(),
            neighbours,
            NeighbourMessageTag::receiver_rank(),
            [&](auto& oa, std::size_t k)
            {
                oa << std::string("from ") + std::to_string(world.rank());
                oa << payload(world.rank(), neighbours[k].rank, 3);
                oa << 0.5 * world.rank();
            },
            [&](auto& ia, std::size_t k)
            {
                ia >> names[k];
                ia >> values[k];
                ia >> scalars[k];
            });
        for (std::size_t k = 0; k < neighbours.size(); ++k)
        {
            EXPECT_EQ(names[k], std::string("from ") + std::to_string(neighbours[k].rank));
            EXPECT_EQ(values[k], payload(neighbours[k].rank, world.rank(), 3));
            EXPECT_EQ(scalars[k], 0.5 * neighbours[k].rank);
        }
    }

    // A neighbour that does not take part is neither sent nor read, and the others still are. Both
    // ranks of a pair decide alike: here, the pairs of odd sum are left out.
    TEST_F(neighbour_exchange, neighbours_that_do_not_take_part_are_skipped)
    {
        const boost::mpi::communicator world;
        const auto neighbours = ring_neighbours();
        auto takes_part       = [&](std::size_t k)
        {
            return (world.rank() + neighbours[k].rank) % 2 == 0 || world.size() == 2;
        };
        std::vector<int> read_from(neighbours.size(), -1);
        detail::exchange_with_neighbours(
            detail::world_neighbour_exchange_context(),
            neighbours,
            NeighbourMessageTag::fixed(3),
            takes_part,
            [&](auto& oa, std::size_t k)
            {
                EXPECT_TRUE(takes_part(k));
                oa << world.rank();
            },
            [&](auto& ia, std::size_t k)
            {
                EXPECT_TRUE(takes_part(k));
                ia >> read_from[k];
            });
        for (std::size_t k = 0; k < neighbours.size(); ++k)
        {
            EXPECT_EQ(read_from[k], takes_part(k) ? neighbours[k].rank : -1);
        }
    }

    // The same message, serialised once, reaches every neighbour; a range of plain ranks is a
    // neighbourhood too.
    TEST_F(neighbour_exchange, same_message_reaches_every_neighbour)
    {
        const boost::mpi::communicator world;
        std::vector<int> ranks;
        for (const auto& neighbour : ring_neighbours())
        {
            ranks.push_back(neighbour.rank);
        }
        std::size_t writes = 0;
        std::vector<std::vector<int>> received(ranks.size());
        detail::exchange_same_with_neighbours(
            detail::world_neighbour_exchange_context(),
            ranks,
            NeighbourMessageTag::receiver_rank(),
            [&](auto& oa)
            {
                ++writes;
                oa << payload(world.rank(), 0, 5);
            },
            [&](auto& ia, std::size_t k)
            {
                ia >> received[k];
            });
        EXPECT_EQ(writes, ranks.empty() ? 0U : 1U);
        for (std::size_t k = 0; k < ranks.size(); ++k)
        {
            EXPECT_EQ(received[k], payload(ranks[k], 0, 5));
        }
    }

    // An exchange started from inside another one would overwrite the buffers in use: it is refused,
    // with an empty neighbourhood too.
    TEST_F(neighbour_exchange, nested_exchange_is_refused)
    {
        const std::vector<int> self{boost::mpi::communicator{}.rank()};
        bool refused       = false;
        bool refused_empty = false;
        detail::exchange_with_neighbours(
            detail::world_neighbour_exchange_context(),
            self,
            NeighbourMessageTag::fixed(11),
            [&](auto& oa, std::size_t)
            {
                try
                {
                    detail::exchange_with_neighbours(
                        detail::world_neighbour_exchange_context(),
                        self,
                        NeighbourMessageTag::fixed(12),
                        [](auto&, std::size_t) {},
                        [](auto&, std::size_t) {});
                }
                catch (const std::logic_error&)
                {
                    refused = true;
                }
                try
                {
                    detail::exchange_with_neighbours(
                        detail::world_neighbour_exchange_context(),
                        std::vector<int>{},
                        NeighbourMessageTag::fixed(12),
                        [](auto&, std::size_t) {},
                        [](auto&, std::size_t) {});
                }
                catch (const std::logic_error&)
                {
                    refused_empty = true;
                }
                oa << 1;
            },
            [](auto& ia, std::size_t)
            {
                int value = 0;
                ia >> value;
            });
        EXPECT_TRUE(refused);
        EXPECT_TRUE(refused_empty);
    }

    // takes_part is asked once per neighbour, whatever it answers: the messages written, sent and
    // received follow that single answer.
    TEST_F(neighbour_exchange, takes_part_is_asked_once_per_neighbour)
    {
        const boost::mpi::communicator world;
        const auto neighbours = ring_neighbours();
        std::vector<std::size_t> asked(neighbours.size(), 0);
        std::vector<int> read_from(neighbours.size(), -1);
        detail::exchange_with_neighbours(
            detail::world_neighbour_exchange_context(),
            neighbours,
            NeighbourMessageTag::fixed(5),
            [&](std::size_t k)
            {
                ++asked[k];
                return asked[k] == 1; // a second question would be answered differently
            },
            [&](auto& oa, std::size_t)
            {
                oa << world.rank();
            },
            [&](auto& ia, std::size_t k)
            {
                ia >> read_from[k];
            });
        for (std::size_t k = 0; k < neighbours.size(); ++k)
        {
            EXPECT_EQ(asked[k], 1U);
            EXPECT_EQ(read_from[k], neighbours[k].rank);
        }
    }

    // When read throws on every rank, the exchange still receives every message and completes every
    // send before the exception escapes: no message is left behind, and the next exchange with the
    // same tag through the same context gets exactly what was written for it.
    TEST_F(neighbour_exchange, failed_read_leaves_no_message_behind)
    {
        const boost::mpi::communicator world;
        const auto neighbours = ring_neighbours();
        if (neighbours.empty())
        {
            GTEST_SKIP() << "needs at least 2 ranks";
        }
        auto& context = detail::world_neighbour_exchange_context();
        const int tag = 9;

        std::size_t reads = 0;
        EXPECT_THROW(detail::exchange_with_neighbours(
                         context,
                         neighbours,
                         NeighbourMessageTag::fixed(tag),
                         [&](auto& oa, std::size_t k)
                         {
                             oa << payload(world.rank(), neighbours[k].rank, 1);
                         },
                         [&](auto&, std::size_t)
                         {
                             ++reads;
                             throw std::runtime_error("read failed");
                         }),
                     std::runtime_error);
        EXPECT_EQ(reads, 1U); // read is not called again once it has thrown

        // once every rank is past the failed exchange, every message sent to this rank was received
        world.barrier();
        int pending = 0;
        MPI_Iprobe(MPI_ANY_SOURCE, tag, world, &pending, MPI_STATUS_IGNORE);
        EXPECT_EQ(pending, 0);

        std::vector<std::vector<int>> received(neighbours.size());
        detail::exchange_with_neighbours(
            context,
            neighbours,
            NeighbourMessageTag::fixed(tag),
            [&](auto& oa, std::size_t k)
            {
                oa << payload(world.rank(), neighbours[k].rank, 2);
            },
            [&](auto& ia, std::size_t k)
            {
                ia >> received[k];
            });
        for (std::size_t k = 0; k < neighbours.size(); ++k)
        {
            EXPECT_EQ(received[k], payload(neighbours[k].rank, world.rank(), 2));
        }
    }

    // An MPI error, here a send to a rank outside the communicator, is thrown as boost::mpi::exception
    // when the communicator returns its errors; the context then refuses any further exchange, since
    // its messages and requests are in an unknown state. The context has its own communicator, so
    // that the context of samurai stays usable.
    TEST_F(neighbour_exchange, mpi_error_is_thrown_and_breaks_the_context)
    {
        const auto comm = returning_errors();
        detail::NeighbourExchangeContext context(comm); // destroyed broken, at the end of the test
        const std::vector<int> outside{comm.size()};
        auto write = [](auto& oa, std::size_t)
        {
            oa << 1;
        };
        auto read = [](auto& ia, std::size_t)
        {
            int value = 0;
            ia >> value;
        };
        EXPECT_THROW(detail::exchange_with_neighbours(context, outside, NeighbourMessageTag::fixed(1), write, read), boost::mpi::exception);
        expect_broken(context);
    }

    // A fixed tag is non-negative and at most MPI_TAG_UB: anything else is refused before any message
    // is sent, and leaves the context usable.
    TEST_F(neighbour_exchange, invalid_tags_are_refused)
    {
        EXPECT_THROW(NeighbourMessageTag::fixed(-20), std::invalid_argument);

        const boost::mpi::communicator world;
        auto& context = detail::world_neighbour_exchange_context();
        const std::vector<int> self{world.rank()};
        int value  = 0;
        auto write = [&](auto& oa, std::size_t)
        {
            oa << world.rank();
        };
        auto read = [&](auto& ia, std::size_t)
        {
            ia >> value;
        };

        int* tag_ub = nullptr;
        int found   = 0;
        MPI_Comm_get_attr(world, MPI_TAG_UB, static_cast<void*>(&tag_ub), &found);
        ASSERT_NE(found, 0);
        if (*tag_ub < std::numeric_limits<int>::max())
        {
            EXPECT_THROW(detail::exchange_with_neighbours(context, self, NeighbourMessageTag::fixed(*tag_ub + 1), write, read),
                         std::invalid_argument);
        }
        detail::exchange_with_neighbours(context, self, NeighbourMessageTag::fixed(*tag_ub), write, read);
        EXPECT_EQ(value, world.rank());
    }

    // Communication starts with the first successful send: a failure in the loop of the sends, before
    // any message is sent, leaves the context usable.
    TEST_F(neighbour_exchange, failure_before_the_first_send_leaves_the_context_usable)
    {
        const auto comm = returning_errors();
        detail::NeighbourExchangeContext context(comm);
        const auto ring = ring_neighbours(comm);
        if (ring.empty())
        {
            GTEST_SKIP() << "needs at least 2 ranks";
        }
        // each neighbour is accessed once to check its tag: the next access, for the first send, fails
        const FailingNeighbourhood neighbours{ring, ring.size()};
        auto write = [&](auto& oa, std::size_t)
        {
            oa << comm.rank();
        };
        std::vector<int> read_from(ring.size(), -1);
        auto read = [&](auto& ia, std::size_t k)
        {
            ia >> read_from[k];
        };
        EXPECT_THROW(detail::exchange_with_neighbours(context, neighbours, NeighbourMessageTag::fixed(2), write, read), std::runtime_error);
        EXPECT_EQ(neighbours.accesses, neighbours.limit + 1); // the failure was injected at the first send
        detail::exchange_with_neighbours(context, ring, NeighbourMessageTag::fixed(2), write, read);
        for (std::size_t k = 0; k < ring.size(); ++k)
        {
            EXPECT_EQ(read_from[k], ring[k].rank);
        }
    }

    // An exception thrown once the messages are in flight, here by the neighbourhood when it is read
    // again to receive, leaves sends and messages pending: the context refuses any further exchange
    // instead of reusing buffers that MPI may still use.
    TEST_F(neighbour_exchange, failure_while_messages_are_in_flight_breaks_the_context)
    {
        const auto comm = returning_errors();
        detail::NeighbourExchangeContext context(comm); // destroyed broken, at the end of the test
        const auto ring = ring_neighbours(comm);
        if (ring.empty())
        {
            GTEST_SKIP() << "needs at least 2 ranks";
        }
        // each neighbour is accessed once to check its tag and once to be sent its message
        const FailingNeighbourhood neighbours{ring, 2 * ring.size()};
        auto write = [&](auto& oa, std::size_t)
        {
            oa << comm.rank();
        };
        auto read = [](auto& ia, std::size_t)
        {
            int value = 0;
            ia >> value;
        };
        EXPECT_THROW(detail::exchange_with_neighbours(context, neighbours, NeighbourMessageTag::fixed(2), write, read), std::runtime_error);
        EXPECT_GT(neighbours.accesses, neighbours.limit); // the failure was injected, after the sends
        expect_broken(context);
    }

    // Communication starts with the first send: an MPI error thrown before it, here by write as the
    // packed archive would throw it on every rank, leaves the context usable.
    TEST_F(neighbour_exchange, mpi_error_before_the_first_send_leaves_the_context_usable)
    {
        const auto comm = returning_errors();
        detail::NeighbourExchangeContext context(comm);
        const std::vector<int> self{comm.rank()};
        int value = -1;
        auto read = [&](auto& ia, std::size_t)
        {
            ia >> value;
        };
        EXPECT_THROW(detail::exchange_with_neighbours(
                         context,
                         self,
                         NeighbourMessageTag::fixed(3),
                         [](auto&, std::size_t)
                         {
                             throw boost::mpi::exception("MPI_Pack", MPI_ERR_OTHER);
                         },
                         read),
                     boost::mpi::exception);
        detail::exchange_with_neighbours(
            context,
            self,
            NeighbourMessageTag::fixed(3),
            [&](auto& oa, std::size_t)
            {
                oa << comm.rank();
            },
            read);
        EXPECT_EQ(value, comm.rank());
    }

    // An MPI error raised by the packed archive inside read, as BOOST_MPI_CHECK_RESULT throws it
    // when MPI_Unpack fails, is not a failure of the callback: it is thrown as boost::mpi::exception
    // and breaks the context. (The exception is thrown by hand: MPICH does not check that MPI_Unpack
    // stays within the message, so no payload makes it fail reliably.)
    TEST_F(neighbour_exchange, mpi_error_in_read_breaks_the_context)
    {
        const auto comm = returning_errors();
        detail::NeighbourExchangeContext context(comm); // destroyed broken, at the end of the test
        const std::vector<int> self{comm.rank()};
        auto write = [](auto& oa, std::size_t)
        {
            oa << 1;
        };
        EXPECT_THROW(detail::exchange_with_neighbours(context,
                                                      self,
                                                      NeighbourMessageTag::fixed(4),
                                                      write,
                                                      [](auto&, std::size_t)
                                                      {
                                                          throw boost::mpi::exception("MPI_Unpack", MPI_ERR_TRUNCATE);
                                                      }),
                     boost::mpi::exception);
        expect_broken(context);
    }

    // Exchanges on the halves of MPI_COMM_WORLD, each with its own context and rings numbered in the
    // half, with both tag conventions; then an exchange on a duplicate of MPI_COMM_WORLD and one
    // through the context of samurai: every message reaches the rank it was meant for.
    TEST_F(neighbour_exchange, contexts_on_other_communicators_are_independent)
    {
        const boost::mpi::communicator world;
        const int color                     = world.rank() % 2;
        const boost::mpi::communicator half = world.split(color);
        // the rank in MPI_COMM_WORLD of the rank `r` of the half
        auto world_rank = [&](int r)
        {
            return 2 * r + color;
        };
        detail::NeighbourExchangeContext half_context(half);
        const boost::mpi::communicator copy(world, boost::mpi::comm_duplicate);
        detail::NeighbourExchangeContext copy_context(copy);

        auto check_exchange = [&](detail::NeighbourExchangeContext& context, auto to_world, NeighbourMessageTag tag, std::size_t round)
        {
            const auto neighbours = ring_neighbours(context.communicator());
            std::vector<std::vector<int>> received(neighbours.size());
            detail::exchange_with_neighbours(
                context,
                neighbours,
                tag,
                [&](auto& oa, std::size_t k)
                {
                    oa << payload(world.rank(), to_world(neighbours[k].rank), round);
                },
                [&](auto& ia, std::size_t k)
                {
                    ia >> received[k];
                });
            for (std::size_t k = 0; k < neighbours.size(); ++k)
            {
                EXPECT_EQ(received[k], payload(to_world(neighbours[k].rank), world.rank(), round))
                    << "round " << round << ", neighbour " << k;
            }
        };
        auto same_rank = [](int r)
        {
            return r;
        };

        for (std::size_t round = 0; round < 4; ++round)
        {
            const auto tag = round % 2 == 0 ? NeighbourMessageTag::fixed(6) : NeighbourMessageTag::receiver_rank();
            check_exchange(half_context, world_rank, tag, round);
            check_exchange(copy_context, same_rank, tag, round);
            check_exchange(detail::world_neighbour_exchange_context(), same_rank, tag, round);
        }
    }
}
