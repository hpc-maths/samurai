// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#ifdef SAMURAI_WITH_MPI

#include <boost/mpi/datatype.hpp>
#include <boost/mpl/bool.hpp>
#include <boost/mpl/int.hpp>
#include <boost/serialization/level.hpp>
#include <boost/serialization/tracking.hpp>

#include "../cell_array.hpp"
#include "../interval.hpp"
#include "../level_cell_array.hpp"

// How boost serialises the cell containers.
//
// By default boost.serialization writes the class information of each class and tracks each object by
// its address, so that sending a level cell array costs a tracked object per interval, with a lookup
// in a tree. The containers are plain values: no class information, no tracking. An interval is a
// record of integers, which boost.mpi sends as one MPI datatype: a vector of intervals leaves in a
// single block.
//
// The message format is not the same as with the traits of boost: every rank of a program must be
// built with them. They are specialisations of class templates, so the macros of boost, which
// are for classes, do not apply. They are declared where the containers are, because the traits of
// a type must be seen before its first serialisation.
namespace boost::serialization
{
    template <class TValue, class TIndex>
    struct implementation_level_impl<const samurai::Interval<TValue, TIndex>>
    {
        using tag  = mpl::integral_c_tag;
        using type = mpl::int_<object_serializable>;
        BOOST_STATIC_CONSTANT(int, value = object_serializable);
    };

    template <class TValue, class TIndex>
    struct tracking_level<samurai::Interval<TValue, TIndex>>
    {
        using tag  = mpl::integral_c_tag;
        using type = mpl::int_<track_never>;
        BOOST_STATIC_CONSTANT(int, value = track_never);
    };

    template <std::size_t dim, class TInterval>
    struct implementation_level_impl<const samurai::LevelCellArray<dim, TInterval>>
    {
        using tag  = mpl::integral_c_tag;
        using type = mpl::int_<object_serializable>;
        BOOST_STATIC_CONSTANT(int, value = object_serializable);
    };

    template <std::size_t dim, class TInterval>
    struct tracking_level<samurai::LevelCellArray<dim, TInterval>>
    {
        using tag  = mpl::integral_c_tag;
        using type = mpl::int_<track_never>;
        BOOST_STATIC_CONSTANT(int, value = track_never);
    };

    template <std::size_t dim, class TInterval, std::size_t max_size>
    struct implementation_level_impl<const samurai::CellArray<dim, TInterval, max_size>>
    {
        using tag  = mpl::integral_c_tag;
        using type = mpl::int_<object_serializable>;
        BOOST_STATIC_CONSTANT(int, value = object_serializable);
    };

    template <std::size_t dim, class TInterval, std::size_t max_size>
    struct tracking_level<samurai::CellArray<dim, TInterval, max_size>>
    {
        using tag  = mpl::integral_c_tag;
        using type = mpl::int_<track_never>;
        BOOST_STATIC_CONSTANT(int, value = track_never);
    };
}

namespace boost::mpi
{
    template <class TValue, class TIndex>
    struct is_mpi_datatype<samurai::Interval<TValue, TIndex>> : mpl::true_
    {
    };
}

#endif
