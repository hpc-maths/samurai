// Copyright 2018-2025 the samurai's authors
// SPDX-License-Identifier:  BSD-3-Clause

#pragma once

#include <cstddef>
#include <utility>

#include "apply.hpp"
#include "lca_view.hpp"

namespace samurai::detail
{
    /// A set expression restricted to a chunk of its rows (see apply_rows): its traversal, by
    /// operator() or apply_op, visits only the rows of the chunk. It is what the scheduler of
    /// row_chunks.hpp gives to the work of a chunk, explicitly: nothing else is restricted.
    template <class Set>
    class RowsOf
    {
      public:

        static constexpr std::size_t dim = Set::dim;

        RowsOf(const Set& set, RowChunk rows)
            : m_set(set)
            , m_rows(rows)
        {
        }

        std::size_t level() const
        {
            return m_set.level();
        }

        const RowChunk& rows() const
        {
            return m_rows;
        }

        template <class Func>
        void operator()(Func&& func) const
        {
            apply_rows(m_set, m_rows, std::forward<Func>(func));
        }

        template <class... ApplyOp>
        void apply_op(ApplyOp&&... op) const
        {
            const std::size_t l = level();
            apply_rows(m_set,
                       m_rows,
                       [l, &op...](auto& interval, auto& index)
                       {
                           (op(l, interval, index), ...);
                       });
        }

      private:

        Set m_set;
        RowChunk m_rows;
    };

    /// The rows `rows` of a set expression.
    template <class Set>
    RowsOf<Set> rows_of(const SetBase<Set>& set, RowChunk rows)
    {
        return RowsOf<Set>(set.derived_cast(), rows);
    }

    /// The rows `rows` of a level cell array.
    template <std::size_t dim, class TInterval>
    auto rows_of(const LevelCellArray<dim, TInterval>& lca, RowChunk rows)
    {
        return rows_of(self(lca), rows);
    }
}
