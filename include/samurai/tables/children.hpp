// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>
#include <iterator>
#include <span>

#include "../algorithm.hpp"
#include "../cell_ref.hpp"
#include "../table.hpp"

// The children family of entry tables: each cell of a set with its children
// in the reference mesh, one level down or, when it has none there, up to
// max_depth levels down.
//
//     auto covered = samurai::children_table([](const auto& mesh, std::size_t level) { return /* set */; });
//     samurai::for_each_entry(mesh, covered(level), [&](const auto& e)
//     {
//         double sum = 0;
//         for (auto child : e.children) { sum += u[child]; }
//         u[e.cell] = sum / e.children.size();
//     });
namespace samurai
{
    // A variable number of cells: for (auto c : cells) { ... u[c] ... }
    class CellRange
    {
      public:

        class iterator
        {
          public:

            using iterator_category = std::forward_iterator_tag;
            using value_type        = CellRef;
            using difference_type   = std::ptrdiff_t;
            using pointer           = void;
            using reference         = CellRef;

            iterator() = default;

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

            iterator operator++(int)
            {
                iterator previous = *this;
                ++m_index;
                return previous;
            }

            bool operator==(const iterator& other) const = default;

          private:

            const std::size_t* m_index = nullptr;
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

        CellRef operator[](std::size_t k) const
        {
            return {m_indices[k]};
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
        struct ChildrenTableEntry
        {
            std::size_t cell;
            PoolRange children;
        };
    }

    // The children family: the children come in the order of a set traversal, x fastest.
    struct ChildrenFamily
    {
        template <class...>
        using row_type = detail::ChildrenTableEntry;

        std::size_t max_depth;

        template <class Mesh, class Set, class Emit, class... Params>
        void record(const Mesh& mesh, Set& set, Emit& emit, const Params&...) const
        {
            constexpr std::size_t dim = Mesh::dim;
            using mesh_id_t           = typename Mesh::mesh_id_t;
            using mesh_interval_t     = typename Mesh::mesh_interval_t;
            using coord_t             = typename Mesh::interval_t::value_t;
            const auto& ref           = mesh[mesh_id_t::reference];

            detail::for_each_table_interval<mesh_interval_t>(
                set,
                [&](const auto& mesh_interval)
                {
                    const std::size_t level = mesh_interval.level;
                    const auto& i           = mesh_interval.i;
                    const auto& index       = mesh_interval.index;
                    const auto first        = memory_offset(mesh, {level, i.start, index});
                    for (auto x = i.start; x < i.end; ++x)
                    {
                        detail::ChildrenTableEntry entry{first + static_cast<std::size_t>(x - i.start), emit.new_range()};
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

        template <class... Params>
        auto visitor(const Params&...) const
        {
            return [](const detail::ChildrenTableEntry& entry, std::span<const std::size_t> pool, auto&& kernel)
            {
                kernel(ChildrenEntry{.cell = CellRef{entry.cell}, .children = CellRange(detail::cells_of(pool, entry.children))});
            };
        }
    };

    // children_table(set_fn, max_depth): each cell of the set that
    // set_fn(mesh, parameters...) builds, with its children.
    template <class SetFn>
    auto children_table(SetFn set_fn, std::size_t max_depth = 1)
    {
        return table(set_fn, ChildrenFamily{max_depth});
    }
}
