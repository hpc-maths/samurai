// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <span>
#include <tuple>
#include <type_traits>
#include <utility>

#include "algorithm.hpp"
#include "cell_ref.hpp"
#include "entry_table.hpp"
#include "stencil.hpp"

// Entry tables: a kernel applied again and again to the cells of a set
// expression, without traversing the set expression each time. The mesh
// records the cells the first time a table is asked for and gives them back
// until its cells change.
//
// A table is described by a set function, a lambda without captures that
// builds a set expression from the mesh and a few parameters (integers or
// directions), and by what an entry holds:
//
//     auto next_cells = samurai::stencil_table(
//         [](const auto& mesh, std::size_t level)
//         {
//             const auto& cells = mesh[mesh_id_t::cells][level];
//             return samurai::intersection(cells, samurai::translate(cells, {-1, 0}));
//         },
//         samurai::Stencil<2, dim>{{0, 0}, {1, 0}}); // s[0]: the cell, s[1]: the next one
//
//     samurai::for_each_entry(mesh, next_cells(level), [&](const auto& s)
//     {
//         du[s[0]] = u[s[1]] - u[s[0]];
//     });
//
// The kernel is called once per cell of the set, and reads and writes any
// field of the mesh through the CellRef of the entry (see cell_ref.hpp).
// children_table gives each cell of the set with its children instead.
namespace samurai
{
    // The cells of one stencil, by their role in the stencil: s[0], s[1], ...
    template <std::size_t N>
    struct StencilEntry
    {
        std::array<std::size_t, N> indices;

        CellRef operator[](std::size_t role) const
        {
            return {indices[role]};
        }
    };

    // A variable number of cells: for (auto c : cells) { ... u[c] ... }
    class CellRange
    {
      public:

        class iterator
        {
          public:

            explicit iterator(const std::size_t* index)
                : m_index(index)
            {
            }

            CellRef operator*() const
            {
                return {*m_index};
            }

            iterator& operator++()
            {
                ++m_index;
                return *this;
            }

            bool operator!=(const iterator& other) const
            {
                return m_index != other.m_index;
            }

          private:

            const std::size_t* m_index;
        };

        explicit CellRange(std::span<const std::size_t> indices)
            : m_indices(indices)
        {
        }

        iterator begin() const
        {
            return iterator(m_indices.data());
        }

        iterator end() const
        {
            return iterator(m_indices.data() + m_indices.size());
        }

        std::size_t size() const
        {
            return m_indices.size();
        }

        bool empty() const
        {
            return m_indices.empty();
        }

      private:

        std::span<const std::size_t> m_indices;
    };

    // One cell and its children.
    struct ChildrenEntry
    {
        CellRef cell;
        CellRange children;
    };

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

        template <std::size_t d>
        std::size_t encode_parameter(const DirectionVector<d>& direction)
        {
            return direction_code<d>(direction);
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
                return direction_from_code<d>(code);
            }
        };

        template <class SetFn, class... Params, class Mesh, std::size_t... I>
        auto make_table_set(const Mesh& mesh, const std::array<std::size_t, sizeof...(Params)>& params, std::index_sequence<I...>)
        {
            return SetFn{}(mesh, parameter_decoder<Params>::decode(params[I])...);
        }

        // The key of a stencil table: the type of the set function, its
        // parameters and the stencil offsets. All members are 8 bytes, so the
        // key has no padding and compares by its bytes.
        template <class SetFn, std::size_t dim, std::size_t N, class... Params>
        struct stencil_table_key
        {
            using entry_type = Rows<N>;

            std::array<std::size_t, sizeof...(Params)> params;
            std::array<std::ptrdiff_t, N * dim> offsets;

            template <class Mesh, class Emit>
            void produce(const Mesh& mesh, Emit& emit) const
            {
                Stencil<N, dim> stencil;
                for (std::size_t k = 0; k < N; ++k)
                {
                    for (std::size_t d = 0; d < dim; ++d)
                    {
                        stencil(k, d) = static_cast<int>(offsets[k * dim + d]);
                    }
                }
                auto set = make_table_set<SetFn, Params...>(mesh, params, std::index_sequence_for<Params...>{});

                // The cells come one by one; consecutive cells whose stencil
                // cells all follow each other in storage are kept as one row.
                Rows<N> row{0, {}};
                auto flush = [&]
                {
                    if (row.len > 0)
                    {
                        emit(row);
                    }
                    row.len = 0;
                };
                for_each_stencil(mesh,
                                 set,
                                 make_stencil_analyzer(stencil),
                                 [&](const auto& cells)
                                 {
                                     bool follows = row.len > 0;
                                     for (std::size_t k = 0; k < N && follows; ++k)
                                     {
                                         follows = static_cast<std::size_t>(cells[k].index) == row.at[k] + row.len;
                                     }
                                     if (!follows)
                                     {
                                         flush();
                                         for (std::size_t k = 0; k < N; ++k)
                                         {
                                             row.at[k] = static_cast<std::size_t>(cells[k].index);
                                         }
                                     }
                                     ++row.len;
                                 });
                flush();
            }
        };

        struct ChildrenTableEntry
        {
            std::size_t cell;
            PoolRange children;
        };

        // The key of a children table: each cell of the set, and its children
        // in the reference mesh at the first of the levels level + 1, ...,
        // level + max_depth that has some, x fastest, as a set traversal gives
        // them.
        template <class SetFn, std::size_t dim, class... Params>
        struct children_table_key
        {
            using entry_type = ChildrenTableEntry;

            std::array<std::size_t, sizeof...(Params)> params;
            std::size_t max_depth;

            template <class Mesh, class Emit>
            void produce(const Mesh& mesh, Emit& emit) const
            {
                using mesh_id_t       = typename Mesh::mesh_id_t;
                using mesh_interval_t = typename Mesh::mesh_interval_t;
                using coord_t         = typename Mesh::interval_t::value_t;
                const auto& ref       = mesh[mesh_id_t::reference];
                auto set              = make_table_set<SetFn, Params...>(mesh, params, std::index_sequence_for<Params...>{});

                for_each_meshinterval<mesh_interval_t>(
                    set,
                    [&](const auto& mesh_interval)
                    {
                        const std::size_t level = mesh_interval.level;
                        const auto& i           = mesh_interval.i;
                        const auto& index       = mesh_interval.index;
                        const auto first        = memory_offset(mesh, {level, i.start, index});
                        for (auto x = i.start; x < i.end; ++x)
                        {
                            ChildrenTableEntry entry{first + static_cast<std::size_t>(x - i.start), emit.new_range()};
                            for (std::size_t depth = 1; depth <= max_depth && entry.children.count == 0 && level + depth <= ref.max_level();
                                 ++depth)
                            {
                                const std::size_t n_per_direction = std::size_t{1} << depth;
                                std::size_t n_children            = 1;
                                for (std::size_t d = 0; d < dim; ++d)
                                {
                                    n_children *= n_per_direction;
                                }
                                xt::xtensor_fixed<coord_t, xt::xshape<dim>> child;
                                xt::xtensor_fixed<coord_t, xt::xshape<dim - 1>> child_index;
                                for (std::size_t c = 0; c < n_children; ++c)
                                {
                                    auto rest = c;
                                    for (std::size_t d = 0; d < dim; ++d)
                                    {
                                        const auto offset = static_cast<coord_t>(rest % n_per_direction);
                                        rest /= n_per_direction;
                                        const coord_t parent = d == 0 ? x : index[d - 1];
                                        child[d]             = static_cast<coord_t>(parent * (coord_t{1} << depth) + offset);
                                    }
                                    // find gives the position of the interval, not the storage index
                                    if (find(ref[level + depth], child) >= 0)
                                    {
                                        for (std::size_t d = 1; d < dim; ++d)
                                        {
                                            child_index[d - 1] = child[d];
                                        }
                                        emit.add(entry.children, memory_offset(mesh, {level + depth, child[0], child_index}));
                                    }
                                }
                            }
                            emit(entry);
                        }
                    });
            }
        };

        template <class Key>
        inline constexpr bool is_stencil_table_key = false;

        template <class SetFn, std::size_t dim, std::size_t N, class... Params>
        inline constexpr bool is_stencil_table_key<stencil_table_key<SetFn, dim, N, Params...>> = true;

        template <class Key>
        inline constexpr bool is_children_table_key = false;

        template <class SetFn, std::size_t dim, class... Params>
        inline constexpr bool is_children_table_key<children_table_key<SetFn, dim, Params...>> = true;
    }

    // A table of stencils laid on the cells of a set expression.
    template <class SetFn, std::size_t N, std::size_t dim>
    class StencilTable
    {
        static_assert(std::is_empty_v<SetFn>, "the set function of a table must not capture anything: pass what it depends on as parameters");

      public:

        StencilTable(SetFn, const Stencil<N, dim>& stencil)
        {
            for (std::size_t k = 0; k < N; ++k)
            {
                for (std::size_t d = 0; d < dim; ++d)
                {
                    m_offsets[k * dim + d] = stencil(k, d);
                }
            }
        }

        // The table for these parameters, given to the set function after the
        // mesh: integers (level, layer...) or directions.
        template <class... Params>
        auto operator()(const Params&... params) const
        {
            return detail::stencil_table_key<SetFn, dim, N, Params...>{{detail::encode_parameter(params)...}, m_offsets};
        }

      private:

        std::array<std::ptrdiff_t, N * dim> m_offsets{};
    };

    // stencil_table(set_fn, stencil): the stencil laid on each cell of the set
    // that set_fn(mesh, parameters...) builds, its cells by role.
    template <class SetFn, std::size_t N, std::size_t dim>
    auto stencil_table(SetFn set_fn, const Stencil<N, dim>& stencil)
    {
        return StencilTable<SetFn, N, dim>(set_fn, stencil);
    }

    // A table of the cells of a set expression with their children.
    template <class SetFn, std::size_t dim>
    class ChildrenTable
    {
        static_assert(std::is_empty_v<SetFn>, "the set function of a table must not capture anything: pass what it depends on as parameters");

      public:

        explicit ChildrenTable(std::size_t max_depth)
            : m_max_depth(max_depth)
        {
        }

        // The table for these parameters, given to the set function after the mesh.
        template <class... Params>
        auto operator()(const Params&... params) const
        {
            return detail::children_table_key<SetFn, dim, Params...>{{detail::encode_parameter(params)...}, m_max_depth};
        }

      private:

        std::size_t m_max_depth;
    };

    // children_table<dim>(set_fn, max_depth): each cell of the set with its
    // children one level down or, when it has none there, up to max_depth
    // levels down.
    template <std::size_t dim, class SetFn>
    auto children_table(SetFn, std::size_t max_depth = 1)
    {
        return ChildrenTable<SetFn, dim>(max_depth);
    }

    // Calls kernel(entry) once per cell of the table, in the order of the set
    // traversal: a StencilEntry for a stencil table, a ChildrenEntry for a
    // children table. The entries come from the table of the mesh when it
    // keeps tables, from a traversal of the set expression otherwise.
    template <class Mesh, class Table, class Kernel>
        requires(detail::is_stencil_table_key<Table> || detail::is_children_table_key<Table>)
    void for_each_entry(const Mesh& mesh, const Table& table, Kernel&& kernel)
    {
        if constexpr (detail::is_children_table_key<Table>)
        {
            detail::for_each_table_entry(mesh,
                                         table,
                                         [&](const detail::ChildrenTableEntry& entry, std::span<const std::size_t> pool)
                                         {
                                             kernel(ChildrenEntry{CellRef{entry.cell}, CellRange(detail::cells_of(pool, entry.children))});
                                         });
        }
        else
        {
            detail::for_each_table_entry(mesh,
                                         table,
                                         [&](const auto& row)
                                         {
                                             constexpr std::size_t n = std::tuple_size_v<decltype(row.at)>;
                                             for (std::size_t k = 0; k < row.len; ++k)
                                             {
                                                 StencilEntry<n> s;
                                                 for (std::size_t r = 0; r < n; ++r)
                                                 {
                                                     s.indices[r] = row.at[r] + k;
                                                 }
                                                 kernel(s);
                                             }
                                         });
        }
    }
}
