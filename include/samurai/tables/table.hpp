// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <type_traits>
#include <utility>

#include "../algorithm.hpp"
#include "../stencil.hpp"
#include "entry_table.hpp"

#include <xtensor/core/xeval.hpp>

// Entry tables: a kernel applied again and again to the cells of a set
// expression, without traversing the set expression each time. The mesh
// records what the traversal gives the first time a table is asked for, and
// gives it back until its cells change.
//
// A table is a set function and a family:
// - the set function is a lambda without captures that builds a set from the
//   mesh and a few parameters: integers, enumerations, or fixed-size arrays of
//   integers (std::array, DirectionVector or any xtensor_fixed of integers,
//   an xtensor expression being evaluated first). A parameter reaches the set
//   function with the type it was given to the table, and the type is part of
//   the name of the table: give a level always as std::size_t, for instance.
//   A capture would hide from the name of the table what the set depends on,
//   and the table recorded for one value would be read back for another. It
//   returns a set expression on the members of the mesh, or a level cell array
//   when it needs a temporary one: an expression must not refer to a level
//   cell array that dies with the function;
// - the family says what an entry holds and how the kernel sees it.
//
//     auto t = samurai::table(set_function, family);
//     samurai::for_each_entry(mesh, t(parameters...), kernel);
//
// stencil_table (tables/stencil.hpp) and children_table (tables/children.hpp)
// are the families of the library, with a shorthand each.
//
// A family is a small struct, trivially copyable, whose members are 8-byte
// integers (they name the table with the parameters, compared by their bytes):
//
//     struct my_family
//     {
//         template <class... Params>
//         using row_type = ...; // what the table keeps, trivially copyable
//
//         // Emits the rows of the cells of `set`, visited with
//         // for_each_table_interval(mesh, set, f): emit(row), and, for a variable
//         // number of cells, emit.new_range() / emit.add(range, index), the row
//         // keeping the PoolRange that the visitor reads with cells_of(pool, range).
//         template <class Mesh, class Set, class Emit, class... Params>
//         void record(const Mesh& mesh, Set& set, Emit& emit, const Params&... params) const;
//
//         // What calls the kernel on the rows: visitor(row, pool, kernel).
//         template <class... Params>
//         auto visitor(const Params&... params) const;
//
//         // Optional: true when record() is a single traversal of `set` with
//         // for_each_table_interval that emits rows without pool, in the order of
//         // the traversal, and uses `set` for nothing else. With OpenMP, the mesh
//         // may then record the table by chunks of rows, by several threads, and
//         // put the chunks end to end: the same table, row for row. A family that
//         // uses the pool does not compile when recorded this way.
//         static constexpr bool row_separable = true;
//     };
namespace samurai
{
    namespace detail
    {
        // A parameter of a table: an integer, an enumeration or a fixed-size
        // array of integers, kept in its key as `slots` 8-byte integers and
        // given back with its type to the set function.
        template <class P>
        struct parameter
        {
            static constexpr bool supported = false;
        };

        template <class P>
            requires std::is_integral_v<P> || std::is_enum_v<P>
        struct parameter<P>
        {
            static_assert(sizeof(P) <= sizeof(std::size_t), "a parameter of an entry table fits in a std::size_t");

            static constexpr bool supported    = true;
            static constexpr std::size_t slots = 1;

            static void encode(const P& p, std::size_t* code)
            {
                code[0] = static_cast<std::size_t>(p);
            }

            static P decode(const std::size_t* code)
            {
                return static_cast<P>(code[0]);
            }
        };

        // The components of an array of N integers, one slot each.
        template <class Array, class I, std::size_t N>
        struct integer_array_parameter
        {
            static_assert(sizeof(I) <= sizeof(std::size_t), "a parameter of an entry table fits in a std::size_t");

            static constexpr bool supported    = true;
            static constexpr std::size_t slots = N;

            static void encode(const Array& array, std::size_t* code)
            {
                for (std::size_t k = 0; k < N; ++k)
                {
                    code[k] = static_cast<std::size_t>(array[k]);
                }
            }

            static Array decode(const std::size_t* code)
            {
                Array array;
                for (std::size_t k = 0; k < N; ++k)
                {
                    array[k] = static_cast<I>(code[k]);
                }
                return array;
            }
        };

        template <class I, std::size_t N>
            requires std::is_integral_v<I>
        struct parameter<std::array<I, N>> : integer_array_parameter<std::array<I, N>, I, N>
        {
        };

        template <class I, std::size_t N>
            requires std::is_integral_v<I>
        struct parameter<xt::xtensor_fixed<I, xt::xshape<N>>> : integer_array_parameter<xt::xtensor_fixed<I, xt::xshape<N>>, I, N>
        {
        };

        // What a table keeps of a parameter: the parameter itself, or the
        // array an xtensor expression evaluates to, such as -direction.
        template <class P>
        auto table_parameter(const P& p)
        {
            if constexpr (parameter<P>::supported)
            {
                return p;
            }
            else if constexpr (xt::is_xexpression<P>::value)
            {
                auto evaluated = xt::eval(p);
                static_assert(parameter<decltype(evaluated)>::supported,
                              "a parameter of an entry table is an integer, an enumeration or a fixed-size array of integers");
                return evaluated;
            }
            else
            {
                static_assert(parameter<P>::supported,
                              "a parameter of an entry table is an integer, an enumeration or a fixed-size array of integers");
                return p;
            }
        }

        template <class P>
        using table_parameter_t = decltype(table_parameter(std::declval<const P&>()));

        // Where each parameter starts in the slots of a key, and their total.
        template <class... Params>
        constexpr auto parameter_offsets()
        {
            std::array<std::size_t, sizeof...(Params) + 1> offsets{};
            std::size_t k = 0;
            ((offsets[k + 1] = offsets[k] + parameter<Params>::slots, ++k), ...);
            return offsets;
        }

        // The family of a key, copied from the table: a member, or a private
        // base when it is empty, since an empty member would add padding and
        // keys compare by their bytes. A family only needs to be copyable.
        template <class Family, bool = std::is_empty_v<Family>>
        struct family_holder
        {
            explicit family_holder(const Family& f)
                : family(f)
            {
            }

            const Family& get_family() const
            {
                return family;
            }

            Family family;
        };

        template <class Family>
        struct family_holder<Family, true> : private Family
        {
            static_assert(!std::is_final_v<Family>, "an empty family of an entry table must not be final");

            explicit family_holder(const Family& f)
                : Family(f)
            {
            }

            const Family& get_family() const
            {
                return *this;
            }
        };

        // The parameters of a key, kept only when there are some.
        template <std::size_t n_slots>
        struct params_holder
        {
            std::array<std::size_t, n_slots> params;
        };

        template <>
        struct params_holder<0>
        {
            static constexpr std::array<std::size_t, 0> params{};
        };

        // The key of a table: its parameters and its family, compared by their bytes.
        template <class SetFn, class Family, class... Params>
        struct table_key : family_holder<Family>,
                           params_holder<parameter_offsets<Params...>().back()>
        {
            using entry_type = typename Family::template row_type<Params...>;
            // Qualified below, so that no name of an empty family, a private
            // base, can make a lookup ambiguous.
            using family_t = family_holder<Family>;
            using params_t = params_holder<parameter_offsets<Params...>().back()>;

            static constexpr auto offsets = parameter_offsets<Params...>();

            // Whether the family records its rows by one traversal of the set, without pool:
            // produce() then also takes a chunk of rows (see TableRecording, entry_table.hpp).
            static constexpr bool row_separable = requires { requires Family::row_separable; };

            table_key(const Family& f, const Params&... p)
                : family_t(f)
            {
                std::size_t k = 0;
                ((parameter<Params>::encode(p, this->params_t::params.data() + offsets[k]), ++k), ...);
            }

            const Family& family() const
            {
                return this->family_t::get_family();
            }

            // Calls f(params...) with the parameters, with their types.
            template <class F>
            decltype(auto) with_parameters(F&& f) const
            {
                return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto)
                {
                    return f(parameter<Params>::decode(this->params_t::params.data() + offsets[I])...);
                }(std::index_sequence_for<Params...>{});
            }

            template <class Mesh, class Emit>
            void produce(const Mesh& mesh, Emit& emit) const
            {
                with_parameters(
                    [&](const auto&... p)
                    {
                        auto set = SetFn{}(mesh, p...);
                        family().record(mesh, set, emit, p...);
                    });
            }

            // The rows of the chunk `rows` of the traversal only: put end to end, the chunks
            // 0 .. rows.count - 1 give what produce(mesh, emit) gives.
            template <class Mesh, class Emit>
                requires row_separable
            void produce(const Mesh& mesh, Emit& emit, RowChunk rows) const
            {
                with_parameters(
                    [&](const auto&... p)
                    {
                        auto set   = SetFn{}(mesh, p...); // may be a level cell array: kept alive here
                        auto chunk = rows_of(set, rows);
                        family().record(mesh, chunk, emit, p...);
                    });
            }
        };

        template <class Key>
        inline constexpr bool is_table_key = false;

        template <class SetFn, class Family, class... Params>
        inline constexpr bool is_table_key<table_key<SetFn, Family, Params...>> = true;
    }

    // Calls f(mesh_interval) on the intervals of `set`, a set expression or a
    // level cell array: what the record() of a family traverses.
    template <class Mesh, class Set, class Func>
    void for_each_table_interval(const Mesh&, Set& set, Func&& f)
    {
        using mesh_interval_t = typename Mesh::mesh_interval_t;
        if constexpr (IsLCA<std::remove_cvref_t<Set>>)
        {
            auto expression = self(set);
            for_each_meshinterval<mesh_interval_t>(expression, std::forward<Func>(f));
        }
        else
        {
            for_each_meshinterval<mesh_interval_t>(set, std::forward<Func>(f));
        }
    }

    // A set function and a family: table(parameters...) is the table for these parameters.
    template <class SetFn, class Family>
    class Table
    {
        static_assert(std::is_empty_v<SetFn> && std::is_default_constructible_v<SetFn>,
                      "the set function of a table must not capture anything, and be written with [] (no capture-default): pass what it "
                      "depends on as parameters");

      public:

        explicit Table(const Family& family)
            : m_family(family)
        {
        }

        // The table for these parameters, given to the set function after the mesh.
        template <class... Params>
        auto operator()(const Params&... params) const
        {
            return detail::table_key<SetFn, Family, detail::table_parameter_t<Params>...>(m_family, detail::table_parameter(params)...);
        }

      private:

        Family m_family;
    };

    template <class SetFn, class Family>
    auto table(SetFn, const Family& family)
    {
        return Table<SetFn, Family>(family);
    }

    // Calls the kernel on the entries of a table, in the order of the set
    // traversal, as its family presents them. The entries come from the table
    // of the mesh when it keeps tables, from a traversal of the set otherwise.
    // An entry, and any range it holds, is valid only during the call of the
    // kernel that receives it: it may point into a buffer that the next row
    // overwrites.
    template <class Mesh, class Key, class Kernel>
        requires detail::is_table_key<Key>
    void for_each_entry(const Mesh& mesh, const Key& key, Kernel&& kernel)
    {
        key.with_parameters(
            [&](const auto&... params)
            {
                const auto visit = key.family().visitor(params...);
                detail::for_each_table_entry(mesh,
                                             key,
                                             [&](const auto& row, std::span<const std::size_t> pool)
                                             {
                                                 visit(row, pool, kernel);
                                             });
            });
    }

    // Same as for_each_entry, for kernels whose entries are independent: no entry reads or writes a
    // cell that another entry of the table writes. With OpenMP, the entries of a table of at least
    // detail::thread_tuning().parallel_replay_min_entries entries are shared out between the threads:
    // the kernel is then called concurrently, and must not throw. It is for_each_entry with one
    // thread, inside a parallel region, when the mesh keeps no tables, and for a smaller table.
    template <class Mesh, class Key, class Kernel>
        requires detail::is_table_key<Key>
    void for_each_entry_parallel(const Mesh& mesh, const Key& key, Kernel&& kernel)
    {
        key.with_parameters(
            [&](const auto&... params)
            {
                const auto visit = key.family().visitor(params...);
                detail::for_each_table_entry_parallel(mesh,
                                                      key,
                                                      [&](const auto& row, std::span<const std::size_t> pool)
                                                      {
                                                          visit(row, pool, kernel);
                                                      });
            });
    }
}
