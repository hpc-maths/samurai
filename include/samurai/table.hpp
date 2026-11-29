// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cassert>
#include <cstddef>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include "algorithm.hpp"
#include "entry_table.hpp"
#include "stencil.hpp"

// Entry tables: a kernel applied again and again to the cells of a set
// expression, without traversing the set expression each time. The mesh
// records what the traversal gives the first time a table is asked for, and
// gives it back until its cells change.
//
// A table is a set function and a family:
// - the set function is a lambda without captures that builds a set from the
//   mesh and a few parameters, integers or vectors (DirectionVector). It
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
//         // Emits the rows of the cells of `set` (see detail::for_each_table_interval):
//         // emit(row), and emit.new_range() / emit.add(range, index) for a variable
//         // number of storage indices kept in the pool of the table.
//         template <class Mesh, class Set, class Emit, class... Params>
//         void record(const Mesh& mesh, Set& set, Emit& emit, const Params&... params) const;
//
//         // What calls the kernel on the rows: visitor(row, pool, kernel).
//         template <class... Params>
//         auto visitor(const Params&... params) const;
//     };
namespace samurai
{
    namespace detail
    {
        // The parameters of a table become 8-byte integers in its key, and
        // come back with their type when the set function is called.
        template <class P>
            requires std::is_integral_v<P>
        std::size_t encode_parameter(const P& p)
        {
            return static_cast<std::size_t>(p);
        }

        // A vector, a direction or an offset, packed as 16 bits per component.
        template <std::size_t d>
        std::size_t encode_parameter(const DirectionVector<d>& vector)
        {
            static_assert(d <= 4, "a vector parameter has at most 4 components");
            std::size_t code = 0;
            for (std::size_t k = 0; k < d; ++k)
            {
                if (vector[k] <= -(1 << 15) || vector[k] >= (1 << 15))
                {
                    throw std::out_of_range("a vector parameter of an entry table has components of 16 bits, in (-32768, 32768)");
                }
                code |= static_cast<std::size_t>(vector[k] + (1 << 15)) << (16 * k);
            }
            return code;
        }

        template <class P>
        struct parameter_decoder
        {
            static P decode(std::size_t code)
            {
                return static_cast<P>(code);
            }
        };

        template <std::size_t d>
        struct parameter_decoder<DirectionVector<d>>
        {
            static DirectionVector<d> decode(std::size_t code)
            {
                DirectionVector<d> vector;
                for (std::size_t k = 0; k < d; ++k)
                {
                    vector[k] = static_cast<int>((code >> (16 * k)) & 0xFFFF) - (1 << 15);
                }
                return vector;
            }
        };

        template <class SetFn, class... Params, class Mesh, std::size_t... I>
        auto make_table_set(const Mesh& mesh, const std::array<std::size_t, sizeof...(Params)>& params, std::index_sequence<I...>)
        {
            return SetFn{}(mesh, parameter_decoder<Params>::decode(params[I])...);
        }

        // Calls f(mesh_interval) on the intervals of `set`, a set expression or
        // a level cell array.
        template <class MeshInterval, class Set, class Func>
        void for_each_table_interval(Set& set, Func&& f)
        {
            if constexpr (IsLCA<std::remove_cvref_t<Set>>)
            {
                auto expression = self(set);
                for_each_meshinterval<MeshInterval>(expression, std::forward<Func>(f));
            }
            else
            {
                for_each_meshinterval<MeshInterval>(set, std::forward<Func>(f));
            }
        }

        // The family of a key, kept only when it holds something: an empty
        // member would add padding, and keys compare by their bytes.
        template <class Family, bool = std::is_empty_v<Family>>
        struct family_holder
        {
            Family family;

            const Family& get_family() const
            {
                return family;
            }
        };

        template <class Family>
        struct family_holder<Family, true>
        {
            static Family get_family()
            {
                return {};
            }
        };

        // The parameters of a key, kept only when there are some.
        template <std::size_t n_params>
        struct params_holder
        {
            std::array<std::size_t, n_params> params;
        };

        template <>
        struct params_holder<0>
        {
            static constexpr std::array<std::size_t, 0> params{};
        };

        // The key of a table: its parameters and its family, compared by their bytes.
        template <class SetFn, class Family, class... Params>
        struct table_key : family_holder<Family>,
                           params_holder<sizeof...(Params)>
        {
            using entry_type = typename Family::template row_type<Params...>;

            // Calls f(params...) with the parameters, with their types.
            template <class F>
            decltype(auto) with_parameters(F&& f) const
            {
                return [&]<std::size_t... I>(std::index_sequence<I...>) -> decltype(auto)
                {
                    return f(parameter_decoder<Params>::decode(this->params[I])...);
                }(std::index_sequence_for<Params...>{});
            }

            template <class Mesh, class Emit>
            void produce(const Mesh& mesh, Emit& emit) const
            {
                with_parameters(
                    [&](const auto&... p)
                    {
                        auto set = SetFn{}(mesh, p...);
                        this->get_family().record(mesh, set, emit, p...);
                    });
            }
        };

        template <class Key>
        inline constexpr bool is_table_key = false;

        template <class SetFn, class Family, class... Params>
        inline constexpr bool is_table_key<table_key<SetFn, Family, Params...>> = true;

        // Calls kernel(row) on the rows of a table, as the family keeps them:
        // for the kernels of the library that work on whole rows.
        template <class Mesh, class Key, class Kernel>
            requires is_table_key<Key>
        void for_each_table_row(const Mesh& mesh, const Key& key, Kernel&& kernel)
        {
            for_each_table_entry(mesh, key, std::forward<Kernel>(kernel));
        }
    }

    // A set function and a family: table(parameters...) is the table for these parameters.
    template <class SetFn, class Family>
    class Table
    {
        static_assert(std::is_empty_v<SetFn>, "the set function of a table must not capture anything: pass what it depends on as parameters");

      public:

        explicit Table(const Family& family)
            : m_family(family)
        {
        }

        // The table for these parameters, given to the set function after the mesh.
        template <class... Params>
        auto operator()(const Params&... params) const
        {
            detail::table_key<SetFn, Family, Params...> key{};
            if constexpr (!std::is_empty_v<Family>)
            {
                key.family = m_family;
            }
            if constexpr (sizeof...(Params) > 0)
            {
                key.params = {detail::encode_parameter(params)...};
            }
            return key;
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
                const auto visit = key.get_family().visitor(params...);
                detail::for_each_table_entry(mesh,
                                             key,
                                             [&](const auto& row, std::span<const std::size_t> pool)
                                             {
                                                 visit(row, pool, kernel);
                                             });
            });
    }
}
