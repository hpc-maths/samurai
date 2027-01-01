// Copyright 2018-2027 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <iterator>
#include <span>
#include <stdexcept>
#include <vector>

#include "../static_algorithm.hpp"
#include "cell_ref.hpp"
#include "row_lookup.hpp"
#include "table.hpp"

// The children family of entry tables: each cell of a set with its children
// in the reference mesh, one level down or, when it has none there, up to
// max_depth levels down. The cells of the set are cells of the reference
// mesh: the table throws std::out_of_range otherwise. A cell may have no
// children at all: e.children is then empty.
//
//     auto covered = samurai::children_table(
//         [](const auto& mesh, std::size_t level)
//         {
//             using mesh_id_t = typename std::decay_t<decltype(mesh)>::mesh_id_t;
//             return intersection(mesh[mesh_id_t::reference][level],
//                                 self(mesh[mesh_id_t::cells][level + 1]).on(level)); // the covered cells
//         });
//     samurai::for_each_entry(mesh, covered(level), [&](const auto& e)
//     {
//         double sum = 0;
//         for (auto child : e.children) { sum += u[child]; }
//         u[e.cell] = sum / static_cast<double>(e.children.size());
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

        // Calls f(mesh_interval, x, cell, children) for each cell of `set`: the interval of the set that holds
        // it, its first coordinate, its storage index and those of its children in the reference mesh, one
        // level down or, when it has none there, up to max_depth levels down. The children come in the order of
        // a set traversal, x fastest, and the span is valid during the call only.
        // Throws std::out_of_range for a cell of the set that is not in the reference mesh.
        template <class Mesh, class Set, class Func>
        void for_each_cell_with_children(const Mesh& mesh, Set& set, std::size_t max_depth, Func&& f)
        {
            constexpr std::size_t dim = Mesh::dim;
            using mesh_id_t           = typename Mesh::mesh_id_t;
            using lca_t               = typename Mesh::lca_type;
            using value_t             = typename lca_t::value_t;
            using row_t               = RowLookup<lca_t>;
            const auto& ref           = mesh[mesh_id_t::reference];

            std::vector<std::size_t> children;
            for_each_table_interval(
                mesh,
                set,
                [&](const auto& mesh_interval)
                {
                    const std::size_t level = mesh_interval.level;
                    const auto& i           = mesh_interval.i;
                    std::array<value_t, dim> coords{};
                    for (std::size_t d = 1; d < dim; ++d)
                    {
                        coords[d] = mesh_interval.index[d - 1];
                    }
                    row_t own(ref[level], coords);

                    // The rows of the children `depth` levels down, the last
                    // direction changing slowest: rows[depth - 1], built when first needed.
                    std::vector<std::vector<row_t>> rows;
                    auto rows_at = [&](std::size_t depth) -> std::vector<row_t>&
                    {
                        while (rows.size() < depth)
                        {
                            const auto n            = static_cast<value_t>(value_t{1} << (rows.size() + 1));
                            const std::size_t count = ce_pow(static_cast<std::size_t>(n), static_cast<unsigned int>(dim - 1));
                            auto& at_depth          = rows.emplace_back();
                            for (std::size_t r = 0; r < count; ++r)
                            {
                                std::array<value_t, dim> child{};
                                auto rest = r;
                                for (std::size_t d = 1; d < dim; ++d)
                                {
                                    child[d] = static_cast<value_t>(coords[d] * n + static_cast<value_t>(rest % static_cast<std::size_t>(n)));
                                    rest /= static_cast<std::size_t>(n);
                                }
                                at_depth.emplace_back(ref[level + rows.size()], child);
                            }
                        }
                        return rows[depth - 1];
                    };

                    for (auto x = i.start; x < i.end; ++x)
                    {
                        const auto* interval = own.interval_of(x);
                        if (interval == nullptr)
                        {
                            throw std::out_of_range("children_table: a cell of the set is not in the reference mesh");
                        }
                        children.clear();
                        for (std::size_t depth = 1; depth <= max_depth && children.empty() && level + depth <= ref.max_level(); ++depth)
                        {
                            const auto n = static_cast<value_t>(value_t{1} << depth);
                            for (auto& row : rows_at(depth))
                            {
                                for (auto child_x = x * n; child_x < (x + 1) * n; ++child_x)
                                {
                                    if (const auto* found = row.interval_of(child_x))
                                    {
                                        children.push_back(static_cast<std::size_t>(found->index + child_x));
                                    }
                                }
                            }
                        }
                        f(mesh_interval, x, static_cast<std::size_t>(interval->index + x), std::span<const std::size_t>(children));
                    }
                });
        }

        // The cells of `set`, at `level`, that have no children down to max_depth levels: those whose entry in
        // children_table(set_fn, max_depth) has none. Throws as for_each_cell_with_children.
        template <class Mesh, class Set>
        auto cells_without_children(const Mesh& mesh, std::size_t level, Set set, std::size_t max_depth)
        {
            typename Mesh::lcl_type childless(level, mesh.origin_point(), mesh.scaling_factor());
            for_each_cell_with_children(mesh,
                                        set,
                                        max_depth,
                                        [&](const auto& mesh_interval, auto x, std::size_t, std::span<const std::size_t> children)
                                        {
                                            if (children.empty())
                                            {
                                                childless[mesh_interval.index].add_interval({x, x + 1});
                                            }
                                        });
            return typename Mesh::lca_type(childless);
        }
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
            detail::for_each_cell_with_children(mesh,
                                                set,
                                                max_depth,
                                                [&](const auto&, auto, std::size_t cell, std::span<const std::size_t> children)
                                                {
                                                    detail::ChildrenTableEntry entry{cell, emit.new_range()};
                                                    for (const std::size_t child : children)
                                                    {
                                                        emit.add(entry.children, child);
                                                    }
                                                    emit(entry);
                                                });
        }

        template <class... Params>
        auto visitor(const Params&...) const
        {
            return [](const detail::ChildrenTableEntry& entry, std::span<const std::size_t> pool, auto&& kernel)
            {
                kernel(ChildrenEntry{.cell = CellRef{entry.cell}, .children = CellRange(cells_of(pool, entry.children))});
            };
        }
    };

    // children_table(set_fn, max_depth): each cell of the set that
    // set_fn(mesh, parameters...) builds, with its children.
    template <class SetFn>
    auto children_table(SetFn set_fn, std::size_t max_depth = 1)
    {
        return samurai::table(set_fn, ChildrenFamily{max_depth});
    }
}
